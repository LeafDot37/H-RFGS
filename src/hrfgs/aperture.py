"""A dense, half-bin angular frame. Learn RF array operators from predicted channels only."""

import torch, numpy as np
from torch import nn
from torch.nn import functional as F
from functools import lru_cache
from .heads import cov

SIZE = 20


@lru_cache(maxsize=4)
def manifold(device):
    # Unit norm receive steering vectors of a 10x10 aperture on the padded DFT lattice.
    f = torch.fft.fftfreq(SIZE, device=device, dtype=torch.float64)
    a = torch.arange(10, device=device, dtype=torch.float64)
    unit = torch.exp(2j * torch.pi * a[:, None] * f[None])
    return torch.kron(unit, unit) / 10.0


@torch.no_grad()
def describe_dense(h, ld):
    b = len(h)
    m = SIZE
    x = torch.fft.fft2(h.reshape(b, 10, 10, -1), s=(m, m), dim=(1, 2), norm="ortho") * (m / 10.0)
    energy = x.abs().square()
    power = energy.sum(-1).clamp_min(1.0e-30)
    total = h.abs().square().sum((-1, -2)).clamp_min(1.0e-30)
    r = cov(h)
    mu = ld * total / 100.0
    eye = torch.eye(100, device=h.device, dtype=r.dtype)
    invx = torch.linalg.solve_triangular(
        torch.linalg.cholesky(r + mu[:, None, None] * eye), manifold(h.device), upper=False
    )
    cap = 1.0 / invx.abs().square().sum(1).view(b, m, m).float().clamp_min(1.0e-32)
    w = energy / power[..., None]
    axis = torch.linspace(0, 1, energy.size(-1), device=h.device)
    tau = (w * axis).sum(-1)
    width = ((w * axis.square()).sum(-1) - tau.square()).clamp_min(0.0).sqrt()
    norm = x / power[..., None].sqrt()
    k1 = (norm.conj() * norm.roll(-1, 1)).sum(-1)
    k2 = (norm.conj() * norm.roll(-1, 2)).sum(-1)
    tr = total[:, None, None]
    parts = [
        (power / tr * 100).clamp_min(1e-13).log() / 5,
        (cap / tr * 1e5).clamp_min(1e-13).log() / 6,
        (cap / power).clamp(1e-12, 1e3).log() / 6,
        w.amax(-1),
        tau,
        width,
        x.sum(-1).abs() / power.sqrt(),
        k1.real,
        k1.imag,
        k2.real,
        k2.imag,
    ]
    return torch.stack(parts, dim=1).float()


def geometry_map(area_factor, tx, rx, sn, cs, dt0):
    # Incident energy and outgoing support from unweighted optical surfaces.
    a, dt, ai, bt, pt = tx
    b, dr, bi, br, pr = rx
    vx = b[:, 0] * cs + b[:, 1] * sn
    vy = -b[:, 0] * sn + b[:, 1] * cs
    vz = b[:, 2]
    mirror = (0.5 - 0.5 * (a * b).sum(1) + ai * bi).clamp(0, 1)
    facing = 0.12 + 0.88 * torch.sigmoid(16 * ai * bi)
    gain = 10.0 ** (
        (
            8.0
            - (
                12.0
                * (torch.atan2(vy, vx).square() + torch.asin(vz.clamp(-1, 1)).square())
                / (65 * np.pi / 180) ** 2
            ).clamp_max(30.0)
        )
        / 10.0
    )
    amp = (pt * pr * area_factor).abs().square() * gain
    broad = amp * facing.square() * (0.1 + 0.9 * ai.abs()) * (0.3 + 0.7 * mirror**3)
    flow = broad * torch.exp(-1.3 * (bt + br))
    excess = (dt + dr - dt0).clamp_min(0) / 10.0
    pack = torch.stack(
        [
            amp,
            broad,
            flow,
            flow * mirror.pow(6),
            flow * (vx > 0),
            flow * excess,
            flow * excess.square(),
            amp * torch.exp(-1.3 * br),
        ],
        1,
    )
    # Bilinear binning on the periodic frequency lattice. Element z is descending.
    m = SIZE
    f = torch.stack([vy, -vz], 1) * (m / 2.0)
    idx = f.floor().long()
    frac = f - idx
    d = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], device=a.device)
    ij = (idx[:, None, :] + d[None]) % m
    weights = torch.where(d[None].bool(), frac[:, None], 1 - frac[:, None]).prod(2)
    x = torch.zeros(m * m, 8, device=a.device)
    x.index_add_(
        0,
        (ij[:, :, 0] * m + ij[:, :, 1]).flatten(),
        (pack[:, None] * weights[:, :, None]).flatten(0, 1),
    )
    maps = x.T.reshape(8, m, m)
    total = maps.sum((1, 2), keepdim=True).clamp_min(1e-24)
    logpower = (maps * m * m / total).clamp_min(1e-8).log() / 6.0
    f0 = maps[2].clamp_min(1.0e-24)
    delay = maps[5] / f0
    return torch.stack(
        [
            logpower[0],
            logpower[1],
            logpower[2],
            logpower[3],
            logpower[7],
            maps[4] / f0,
            delay.clamp(0, 3),
            (maps[6] / f0 - delay.square()).clamp_min(0).sqrt().clamp_max(3),
            (maps[2] / maps[1].clamp_min(1e-24)).clamp(0, 1),
        ]
    )


class Dense(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in ("dense", "flux", "residual")
        self.mode = mode
        self.register_buffer("mu", torch.zeros(58))
        self.register_buffer("sd", torch.ones(58))
        a = torch.fft.fftfreq(SIZE) * 2
        u, v = torch.meshgrid(a, a, indexing="ij")
        coords = torch.stack([u, -v, u.abs(), v.abs(), (u * u + v * v).sqrt()])
        self.register_buffer("coords", coords[None])
        self.scene = nn.Sequential(nn.Linear(58, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU())
        self.gain = nn.Linear(16, 2)
        depth = 32 if mode == "dense" else 41
        self.kernel = nn.Sequential(
            nn.Conv2d(depth, 32, 3, padding=1, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv2d(32, 10, 1),
        )
        for p in [self.gain, self.kernel[-1]]:
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)

    def forward(self, g, local, h, ld):
        ctx = self.scene(((g - self.mu) / self.sd).clamp(-4, 4))
        a = self.gain(ctx)
        offset = 13.0 * torch.tanh(a[:, 0] / 3.0)
        loading = (ld * 10.0 ** (2.4 * torch.tanh(a[:, 1] / 2.0))).clamp(1.0e-8, 0.01)
        if self.mode == "dense":
            local = local[:, :11]
        inp = torch.cat(
            [
                local,
                self.coords.expand(len(ctx), -1, -1, -1),
                ctx[:, :, None, None].expand(-1, -1, SIZE, SIZE),
            ],
            1,
        )
        v = self.kernel(inp)
        w = h[:1].abs().square().sum(1, keepdim=True)
        p = w / w.sum(-1, keepdim=True).clamp_min(1.0e-30)
        z = h - h.sum(-1, keepdim=True) * p
        x = torch.fft.fft2(z.reshape(len(h), 10, 10, -1), s=(SIZE, SIZE), dim=(1, 2), norm="ortho")
        scale = torch.polar(
            torch.exp(1.6 * torch.tanh(v[:, 0] / 2.0)), 1.2 * torch.tanh(v[:, 1] / 2.0)
        )
        delta = x * (scale[..., None] - 1.0)
        for j, (axis, step) in enumerate([(1, -1), (1, 1), (2, -1), (2, 1)]):
            b = torch.complex(v[:, 2 + j * 2].tanh(), v[:, 3 + j * 2].tanh())
            neighbour = x.roll(step, axis)
            if self.mode == "residual":
                # Remove deterministic overlap between adjacent, oversampled DFT atoms.
                phase = 2 * torch.pi * step * torch.arange(10, device=x.device) / SIZE
                neighbour = neighbour - torch.exp(1j * phase).mean() * x
            delta = delta + 0.15 * b[..., None] * neighbour
        diff = torch.fft.ifft2(delta, dim=(1, 2), norm="ortho")[:, :10, :10].reshape_as(h)
        return (h + diff) * 10 ** (offset[:, None, None] / 20), loading


def support(area_factor, tx, rx, sn, cs, direct):
    a, dt, ai, bt, pt = tx
    b, dr, bi, br, pr = rx
    vx = b[:, 0] * cs + b[:, 1] * sn
    vy = -b[:, 0] * sn + b[:, 1] * cs
    vz = b[:, 2]
    m = SIZE
    ij = torch.round(torch.stack([vy, -vz], 1) * (m / 2.0)).long() % m
    index = ij[:, 0] * m + ij[:, 1]
    # Bins represent the excess path length, referenced to the geometric first arrival.
    extra = (dt + dr - direct).clamp_min(0)
    tau = (extra * (1e10 / 299792458.0)).long().clamp(0, 767)
    facing = (ai * bi).clamp_min(0.0)
    align = (0.5 - 0.5 * (a * b).sum(1) + ai * bi).clamp(0.0, 1.0)
    amp = (pt * pr * area_factor).abs().square()
    f = amp * (0.005 + facing) * torch.exp(-1.8 * (bt + br))
    weights = torch.stack(
        [
            amp,
            amp * torch.exp(-2 * bt),
            amp * torch.exp(-2 * br),
            f,
            f * (vx > 0),
            f * align**32,
            f * (dr < 2.0),
            f * (dt < 2.0),
            f * bi.abs(),
            f * ai.abs(),
            f / (dr + 0.05),
        ],
        1,
    )
    vals = torch.zeros(m * m, weights.size(1), device=a.device)
    vals.index_add_(0, index, weights)
    h = torch.zeros(m * m * 768, device=a.device)
    h.index_add_(0, index * 768 + tau, f)
    z = h.reshape(m * m, 768)
    q = z / z.sum(1, keepdim=True).clamp_min(1.0e-25)
    p = vals[:, 3].clamp_min(1.0e-25)
    e = -(q * torch.log(q.clamp_min(1e-15))).sum(1)
    shape = torch.stack(
        [
            e / 5.0,
            q.amax(1),
            q[:, :8].sum(1),
            q[:, :40].sum(1),
            q[:, :150].sum(1),
            (vals[:, 1] / vals[:, 0].clamp_min(1.0e-25)).clamp(0, 1),
            (vals[:, 2] / vals[:, 0].clamp_min(1.0e-25)).clamp(0, 1),
            ((p / p.mean()).clamp_min(1.0e-8)).log() / 6.0,
            (vals[:, 10] / p).clamp_max(4.0),
        ],
        1,
    )
    return torch.cat([shape, (vals[:, 4:10] / p[:, None]).clamp(0, 1)], 1).T.reshape(15, m, m)


class Support(Dense):
    def __init__(self, mode):
        extra = mode in ("geo", "joint")
        assert extra or mode == "peak"
        super().__init__("flux")
        if extra:
            self.kernel[0] = nn.Conv2d(56, 32, 3, padding=1, padding_mode="circular")
        self.mode = mode

    def forward(self, g, x, h, ld):
        return super().forward(g, x[:, :20] if self.mode == "peak" else x, h, ld)


def features_at_link(mode, scene, tx, rx, q, h, ld):
    """Use the isotropic reference and local optical rays, independent of TX weights."""
    x = describe_dense(h[:1], ld[None])
    if mode == "dense":
        return x

    def values(leg):
        return leg.direction, leg.distance, leg.incidence, leg.blockage, leg.carrier

    args = (scene.area_factor, values(tx), values(rx), q[28], q[29], (q[3] * 3).exp())
    channels = [x, geometry_map(*args)[None]]
    if mode in ("geo", "joint"):
        channels.append(support(*args)[None])
    return torch.cat(channels, 1)
