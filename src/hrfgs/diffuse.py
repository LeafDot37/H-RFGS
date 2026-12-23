"""A positive angular scattering density adds covariance on the residual aperture.
The renderer still receives one complex channel. Its sum across delays is fixed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .aperture import SIZE, manifold


@torch.no_grad()
def factor(h):
    # Give the null space a deterministic unitary completion on active delay samples.
    # No path earlier than the geometric first arrival is introduced.
    b, r, t = h.shape
    valid = h.abs().square().sum(1, keepdim=True) > 0.0
    count = valid.sum(-1, keepdim=True).clamp_min(1)
    p = valid / count
    h0 = h.to(torch.complex128)
    co = h0.sum(-1, keepdim=True) * p.double()
    scale = h0.norm(dim=(1, 2), keepdim=True).clamp_min(1.0e-28)
    z = (h0 - co) / scale
    # Exact orthogonal harmonics if the active support exceeds the aperture dimension.
    k = torch.arange(1, r + 1, device=h.device, dtype=torch.float64)[None, :, None]
    phase = 2.0 * torch.pi * k * valid.double().cumsum(-1) / count
    u = torch.exp(1j * phase) * valid / count.sqrt()
    z = z + 1.0e-5 * u
    z = z - z.sum(2, keepdim=True) * p
    eig, v = torch.linalg.eigh(z @ z.mH)
    eig = eig.flip(1).clamp_min(1.0e-14)
    v = v.flip(-1)
    code = (v.mH @ z) * eig.rsqrt()[..., None]
    return v.cfloat(), eig.float(), code.cfloat(), p


class Diffuse(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in ("power", "offset", "shrink")
        self.mode = mode
        self.register_buffer("mu", torch.zeros(58))
        self.register_buffer("sd", torch.ones(58))
        a = 2 * torch.fft.fftfreq(SIZE)
        u, v = torch.meshgrid(a, a, indexing="ij")
        self.register_buffer(
            "coords", torch.stack([u, -v, u.abs(), v.abs(), (u * u + v * v).sqrt()])[None]
        )
        self.scene = nn.Sequential(nn.Linear(58, 40), nn.SiLU(), nn.Linear(40, 16), nn.SiLU())
        self.gain = nn.Linear(16, 4)
        self.local = nn.Sequential(
            nn.Conv2d(41, 40, 3, padding=1, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv2d(40, 40, 3, padding=1, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv2d(40, 3, 1),
        )
        for p in [self.gain, self.local[-1]]:
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)

    def init_stats(self, x):
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0).clamp_min(0.01))

    def coefficients(self, ctx, features):
        return self.gain(ctx), self.local(features).flatten(2)

    def forward(self, g, local, h, ld, v=None, e=None, code=None, p=None):
        if v is None:
            v, e, code, p = factor(h)
        b = len(h)
        ctx = self.scene(((g - self.mu) / self.sd).clamp(-4, 4))
        features = torch.cat(
            [
                local,
                self.coords.expand(b, -1, -1, -1),
                ctx[:, :, None, None].expand(-1, -1, SIZE, SIZE),
            ],
            1,
        )
        f, x = self.coefficients(ctx, features)
        scale = 10.0 ** (0.65 * torch.tanh(f[:, 0] / 3.0))
        load = (ld * 10.0 ** (-0.8 + 2.9 * torch.tanh(f[:, 1] / 2.0))).clamp(1.0e-10, 0.01)
        strength = 10.0 ** (-3.0 + 3.5 * torch.tanh(f[:, 2] / 3.0))

        # Positive angular density. Seed with a tempered geometric visibility prior.
        weight = (10.0 * torch.tanh((x[:, 0] + 0.7 * local[:, 13].flatten(1)) / 3.0)).softmax(1)
        A = manifold(h.device).to(torch.complex64)
        if self.mode == "offset":
            # Learn a bounded sub-bin shift of each diffuse propagation direction.
            ix = torch.arange(100, device=h.device, dtype=torch.float32)
            pos = torch.stack([ix // 10 - 4.5, ix % 10 - 4.5], -1)
            angle = (pos @ torch.tanh(x[:, 1:])) * (torch.pi / SIZE)
            A = A[None] * torch.exp(1j * angle)
        C = (v.mH @ A) * (strength[:, None, None] * weight[:, None, :]).sqrt()
        eig = e.double()
        if self.mode == "shrink":
            # Retain resolved components and attenuate unreliable small modes.
            cutoff = 10.0 ** (-5.0 + 2.0 * torch.tanh(f[:, 3:] / 3.0))
            eig = eig * (0.015 + 0.985 * eig / (eig + cutoff))
        u = C.cdouble()
        d = u @ u.mH + torch.diag_embed(eig.clamp_min(1.0e-14))
        L = torch.linalg.cholesky(d)
        r = v @ (L.to(code.dtype) @ code)
        r = r - r.sum(-1, keepdim=True) * p
        out = h.sum(-1, keepdim=True) * p + r * h.norm(dim=(1, 2), keepdim=True)
        return out * scale[:, None, None], load


class ContextDiffuse(Diffuse):
    """Dense visibility and excess-delay features at multiple angular scales."""

    def __init__(self, mode):
        super().__init__("shrink")
        self.features_mode = "joint"
        if mode == "context":
            self.local = nn.Sequential(
                nn.Conv2d(56, 64, 3, padding=1, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv2d(64, 64, 3, padding=2, dilation=2, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv2d(64, 48, 3, padding=1, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv2d(48, 3, 1),
            )
        elif mode == "support":
            self.local[0] = nn.Conv2d(56, 40, 3, padding=1, padding_mode="circular")
        else:
            raise ValueError("Unknown optical context configuration")


class Block(nn.Module):
    def __init__(self, c, rate):
        super().__init__()
        self.delta = nn.Sequential(
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, dilation=rate, padding=rate, padding_mode="circular"),
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Conv2d(c, c, 1),
        )

    def forward(self, x):
        return x + 0.4 * self.delta(x)


class Expanded(Diffuse):
    """Circular residual network over the angular aperture, with optional gain pooling."""

    def __init__(self, mode):
        super().__init__("shrink")
        assert mode in ["pooled", "depth", "global", "deep"]
        self.features_mode = "joint"
        self.pool = mode in ("pooled", "global", "deep")
        c = 80 if mode == "deep" else 64
        if mode == "pooled":
            self.encoder = nn.Sequential(
                nn.Conv2d(56, 64, 3, padding=1, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv2d(64, 64, 3, padding=2, dilation=2, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv2d(64, 48, 3, padding=1, padding_mode="circular"),
                nn.SiLU(),
            )
            c = 48
        else:
            rates = (1, 2, 4, 2, 1) if mode != "deep" else (1, 2, 3, 4, 4, 3, 2, 1)
            self.encoder = nn.Sequential(
                nn.Conv2d(56, c, 3, padding=1, padding_mode="circular"),
                *[Block(c, i) for i in rates],
                nn.GroupNorm(8, c),
                nn.SiLU()
            )
        self.local = nn.Conv2d(c, 1, 1)
        nn.init.zeros_(self.local.weight)
        nn.init.zeros_(self.local.bias)
        if self.pool:
            self.adjust = nn.Sequential(nn.Linear(16 + 2 * c, 64), nn.SiLU(), nn.Linear(64, 4))
            nn.init.zeros_(self.adjust[-1].weight)
            nn.init.zeros_(self.adjust[-1].bias)

    def coefficients(self, ctx, features):
        z = self.encoder(features)
        f = self.gain(ctx)
        if self.pool:
            pooled = torch.cat([ctx, z.mean((2, 3)), z.std((2, 3))], 1)
            f = f + 1.8 * torch.tanh(self.adjust(pooled) / 2.0)
        return f, self.local(z).flatten(2)
