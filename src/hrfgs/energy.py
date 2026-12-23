"""Learned delay redistribution and power calibration for a predicted complex field.

The delay transform is a product of low-rank unitary matrices on the right.
Each fixes the all-ones vector. It therefore preserves the entire received
covariance, coherent CBF channel and total energy. No occupied support expands.
"""

import torch
from torch import nn


def pd(y):
    return y.abs().square().sum(-2)


def norm(x):
    return x.norm(dim=-1, keepdim=True).clamp_min(1.0e-20)


def unit(x):
    return x / norm(x)


def zero(x, active):
    return active * (
        x - (x * active).sum(-1, keepdim=True) / active.sum(-1, keepdim=True).clamp_min(1.0)
    )


def dot(a, b):
    return (a.conj() * b).sum(-1, keepdim=True)


@torch.no_grad()
def modes(h, active):
    # The vectors span energetic delay patterns in the predicted channel.
    # A short subspace iteration avoids an EVD in the deployed transport.
    b, n, t = h.shape
    x = h / h.norm(dim=(1, 2), keepdim=True).clamp_min(1.0e-24)
    mat = zero(x, active[:, None])
    ans = []
    for j in range(3):
        k = mat.abs().square().sum(1).argmax(1)
        a = mat[torch.arange(b, device=h.device), :, k]
        for step in range(2):
            u = unit(zero((mat.mH @ a.unsqueeze(-1)).squeeze(-1), active))
            for prev in ans:
                u = u - prev * dot(prev, u)
            u = unit(u)
            a = (mat @ u.unsqueeze(-1)).squeeze(-1)
        ok = (a.norm(dim=1, keepdim=True) > 1.0e-6) & (active.sum(1, keepdim=True) > 4)
        u = unit(zero(u, active)) * ok
        ans.append(u)
        mat = mat - a[:, :, None] * u.conj()[:, None, :]
    return torch.stack(ans, 1)


def twist(h, active, vec, weights):
    # Cayley transform in the plane spanned by u and its orthogonal residual.
    # u is complex unit length, v may have zero length. Both have zero sum.
    for u, amp in zip(vec.unbind(1), weights.unbind(1)):
        a = zero(u * amp, active)
        v = a - u * dot(u, a)
        d = dot(v, v).real
        m = 2.0 / (1.0 + d)
        hu = h @ u.unsqueeze(-1)
        hv = h @ v.unsqueeze(-1)
        h = h + m[:, :, None] * (
            (hu - hv) @ v.conj().unsqueeze(-2) - (d[:, :, None] * hu + hv) @ u.conj().unsqueeze(-2)
        )
    return h


@torch.no_grad()
def inputs(g, x, h0, h, ld):
    b, r, t = h.shape
    a = (pd(h0) > 0).float()
    time = torch.arange(t, device=h.device, dtype=h.real.dtype)[None].expand(b, -1)
    first = torch.where(a > 0, time, 300.0).amin(1, keepdim=True)
    lag = (time - first).clamp_min(0)
    vec = modes(h, a)
    loc = [a, time / 256.0, lag / 128.0, torch.exp(-lag / 8.0), torch.exp(-lag / 32.0)]
    prof = []
    for y in [h0, h]:
        p = pd(y)
        p = p / p.sum(-1, keepdim=True).clamp_min(1.0e-30)
        q = (y.sum(-1)[:, None].conj() @ y).squeeze(1).abs()
        q = q / (y.norm(dim=1) * y.sum(-1).norm(dim=1, keepdim=True)).clamp_min(1.0e-26)
        loc.extend([p, p.sqrt(), p.clamp_min(1.0e-9).log() / 10.0, p.cumsum(-1), q])
        prof.extend(
            [
                p.max(1).values,
                (p * time).sum(1),
                (p * time.square()).sum(1).sqrt(),
                -(p * p.clamp_min(1.0e-20).log()).sum(1),
            ]
        )
    loc.extend(vec.abs().unbind(1))
    l = torch.stack(loc, dim=1)
    pool = torch.cat([x.mean((2, 3)), x.std((2, 3)), x.amax((2, 3))], 1)
    z = torch.cat(
        [
            g,
            pool,
            torch.stack(
                prof + [ld.log10(), first[:, 0], a.sum(-1), 10.0 * pd(h).sum(1).log10()], 1
            ),
        ],
        1,
    )
    return z, l, vec


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(48, 48, 5, padding=2 * d, dilation=d),
            nn.GroupNorm(6, 48),
            nn.SiLU(),
            nn.Conv1d(48, 48, 1),
        )

    def forward(self, x):
        return x + 0.4 * self.net(x)


class DelayTransport(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.register_buffer("mu", torch.zeros(n))
        self.register_buffer("sd", torch.ones(n))
        self.gain = nn.Sequential(
            nn.Linear(n, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.ctx = nn.Sequential(nn.Linear(n, 64), nn.SiLU(), nn.Linear(64, 12))
        self.shift = nn.Sequential(
            nn.Conv1d(18 + 12, 48, 5, padding=2),
            *[Residual(d) for d in (1, 2, 4, 8)],
            nn.GroupNorm(6, 48),
            nn.SiLU(),
            nn.Conv1d(48, 3, 1)
        )
        for layer in [self.gain[-1], self.shift[-1]]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, z, l):
        x = ((z - self.mu) / self.sd).clamp(-5.0, 5.0)
        db = 10.0 * torch.tanh(self.gain(x).squeeze(1) / 5.0)
        ctx = self.ctx(x)[:, :, None].expand(-1, -1, l.shape[2])
        gates = 0.50 * torch.tanh(self.shift(torch.cat([l, ctx], 1)))
        return db, gates


@torch.no_grad()
def strong(y, ld, db, a):
    # Change energy of the coherent component and dominant receive modes.
    # Hold the absolute diagonal loading constant. This avoids changing weak
    # modes just to correct the total received power. MVDR is still recomputed.
    x = y.cdouble()
    w = a.double()[:, None]
    p = w / w.sum(-1, keepdim=True).clamp_min(1.0)
    mean = x.sum(-1, keepdim=True) * p
    r = x - mean
    e, v = torch.linalg.eigh(r @ r.mH)
    e = e.clamp_min(0.0)
    src = x.abs().square().sum((1, 2))
    weight = e / (e + src[:, None] * 0.0005)
    b = mean + v @ (weight[:, :, None] * (v.mH @ r))
    # Find the root closest to a global positive rescaling.
    target = 10.0 ** (0.1 * db.double())
    a2 = b.abs().square().sum((1, 2)) / src
    ab = (x.conj() * b).real.sum((1, 2)) / src
    beta = (target - 1.0) / (
        ab + (ab.square() + (target - 1.0) * a2).clamp_min(0.0).sqrt()
    ).clamp_min(1.0e-18)
    beta = beta.clamp_min(-0.98)
    out = x + beta[:, None, None] * b
    ratio = out.abs().square().sum((1, 2)) / src
    return out.to(y.dtype), (ld / ratio).float()


@torch.no_grad()
def correct(net, g, x, raw, h, loading, *, mode="both"):
    """Apply a link-level correction to one 1x1 isotropic TX channel."""
    if mode not in ("delay", "dominant", "both"):
        raise ValueError("Unknown energy correction mode")
    z, l, vec = inputs(g, x, raw, h, loading)
    db, amps = net(z, l)
    a = l[:, 0]
    if mode != "delay":
        h, loading = strong(h, loading, db, a)
    if mode != "dominant":
        h = twist(h, a, vec, amps)
    return h, loading
