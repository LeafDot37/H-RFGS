"""Frozen per-surface coefficients and conditional beam-space correction."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .operators import element_positions


def fft(x):
    return torch.fft.fft2(x.reshape(len(x), 10, 10, -1), dim=(1, 2), norm="ortho").flatten(1, 2)


def inv(x):
    return torch.fft.ifft2(x.reshape(len(x), 10, 10, -1), dim=(1, 2), norm="ortho").flatten(1, 2)


def cov(x):
    xc = x.to(torch.complex128)
    return xc @ xc.mH


def small(i, out, w):
    return nn.Sequential(nn.Linear(i, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, out))


def independent(q, path, tau, scales, h):
    # The order matches the 18 query features of the mirror control without predicting G10.
    d = (tau[0] * 0.299792458).clamp_min(0.1)
    ray = (q[7:10] - q[4:7]) * 10 / d
    p = h[1].abs().square().sum(-2)
    k = (tau[0] * 2).floor().long().clamp(0, 255)
    early = p[: k + 5].sum()
    return torch.cat(
        [
            q[:3],
            d.log()[None] / 3,
            ray,
            q[13:15],
            scales.log(),
            path[0].norm().log()[None],
            p.max()[None],
            early[None],
            q[12:15].abs(),
        ]
    )


class TransportHead(nn.Module):
    """The amplitude head produces a local RF coefficient before any RX is specified.
    The alternative angular head uses three surface responses at the receiver.
    """

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.register_buffer("mu", torch.zeros(34))
        self.register_buffer("sd", torch.ones(34))
        self.register_buffer("pmu", torch.zeros(30))
        self.register_buffer("psd", torch.ones(30))
        self.base = small(34, 6, 48)
        self.path = small(30, 8, 64)
        self.register_buffer(
            "yz", torch.as_tensor(np.stack(element_positions(10, 10)), dtype=torch.float32)
        )
        if kind == "amplitude":
            self.point = small(18, 5, 32)
        elif kind == "angular":
            self.mix = small(34, 6, 32)
            self.local = small(39, 2, 48)
            self.register_buffer("uv", torch.zeros(1, 100, 2))
        else:
            raise ValueError(f"Unsupported field checkpoint {kind}")

    def incident(self, scene, tx):
        if self.kind != "amplitude":
            return None
        a, ai, dt, bt = tx.direction, tx.incidence, tx.distance, tx.blockage
        normal = scene.normals * ai.sign()[:, None]
        attrs = torch.stack([scene.area_factor.log() + 8.0, scene.surface["conf"]], 1)
        feat = torch.cat(
            [
                scene.xyz / 6.0,
                normal,
                a,
                torch.cross(a, normal, dim=-1),
                attrs,
                torch.stack(
                    [ai.abs(), torch.log(dt) / 3.0, torch.log1p(bt), bt.clamp_max(3.0) / 3.0], 1
                ),
            ],
            1,
        )
        return torch.exp(2.4 * torch.tanh(self.point(feat)[:, 0] / 2))

    def mixture(self, q, bank, scales):
        code = ((q - self.mu) / self.sd).clamp(-4, 4)
        x = self.mix(code)
        c = torch.polar(x[:3].softmax(0), 2.5 * torch.tanh(x[3:]))
        base = (bank * c[:, None, None]).sum(0)
        e = fft(bank).abs().square().sum(-1)
        inp = torch.cat(
            [code[None].expand(100, -1), self.uv[0], ((e.clamp_min(1e-12).log() + 5.0) / 3.0).T], 1
        )
        g = self.local(inp)
        angular = torch.polar(torch.exp(2.6 * torch.tanh(g[:, 0] / 2)), torch.tanh(g[:, 1] / 2))
        base = inv(fft(base[None]) * angular[None, :, None])[0]
        return c / scales / base.norm().clamp_min(1e-10), angular

    def forward(self, q, s, feat, path, tau, valid):
        """The first channel is always the unit isotropic field. All rows share its gains."""
        out = self.base(((q - self.mu) / self.sd).clamp(-4, 4))
        gate = torch.sigmoid(4.0 - 10 * q[0] - 2.5 * q[1] + 2 * torch.tanh(out[0]))
        scale_db = -32.0 + 28 * torch.tanh(out[1] / 3.0)
        loading = 10.0 ** (-4.0 + 3.0 * torch.tanh(out[2] / 2.5))
        ratio = torch.exp(2.6 * torch.tanh(out[3] / 2.0))
        weights = s[:1].abs().square().sum(1, keepdim=True)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-10)
        diffuse = (s + (ratio - 1.0) * s.sum(-1, keepdim=True) * weights) * 10.0 ** (
            scale_db / 20.0
        )
        k = (tau * 2.0).floor().long().clamp(0, 255)
        h = torch.zeros_like(s)

        def add(value, index):
            h.index_add_(2, index, value.transpose(1, 2))

        add(path[:, :1] * gate, k[:1])
        p = self.path(((feat - self.pmu) / self.psd).clamp(-4, 4))
        support = valid * (1.0 / (1 + (feat[:, 12] / 0.25) ** 3))
        atten = support * torch.exp(-0.75 * (feat[:, 19] + feat[:, 21]))
        alpha = atten * torch.exp(3.0 * torch.tanh(p[:, 0] / 2)) * 0.42
        phase = torch.pi + torch.pi * torch.tanh(p[:, 1] / 2)
        amp = torch.polar(alpha, phase)
        ray = path[:, 1:]
        add(amp[None, :, None] * ray, k[1:])
        extra = atten * torch.exp(4 * torch.tanh(p[:, 2] / 2)) * 0.77
        echo = ray * extra[None, :, None] * (0.5**0.5)
        add(echo, (k[1:] + 1).clamp(max=255))
        add(-echo, (k[1:] + 2).clamp(max=255))
        return h + diffuse, loading, gate, amp, extra


@torch.no_grad()
def describe(q, h, ld):
    # This function is evaluated entirely from the estimated H and geometry.
    b = fft(h)
    r = cov(b)
    power = r.diagonal(dim1=1, dim2=2).real.float()
    tr = power.sum(1)
    frac = power / tr[:, None]
    eye = torch.eye(100, device=q.device, dtype=r.dtype)
    invr = torch.cholesky_inverse(torch.linalg.cholesky(r + (ld * tr / 100)[:, None, None] * eye))
    residual = 1.0 / invr.diagonal(dim1=1, dim2=2).real.float()
    a = b.abs().square()
    taps = torch.linspace(0, 1, b.size(-1), device=b.device)
    p = a / power.unsqueeze(-1).clamp_min(1e-25)
    delay = (p * taps).sum(-1)
    length = (p * taps.square()).sum(-1) - delay.square()
    local = torch.stack(
        [
            (frac * 100).clamp_min(1e-12).log() / 5.0,
            (residual / tr[:, None] * 1.0e5).clamp_min(1e-12).log() / 6.0,
            (residual / power.clamp_min(1e-20)).clamp(1e-12, 1e3).log() / 6.0,
            p.amax(-1),
            delay,
            length.clamp_min(0.0).sqrt(),
            b.sum(-1).abs() / power.clamp_min(1e-25).sqrt(),
        ],
        1,
    )
    # Normalized coherence with neighbouring array modes.
    normed = r / (power[:, :, None] * power[:, None, :]).clamp_min(1.0e-40).sqrt()
    b1 = (
        normed.reshape(len(q), 100, 10, 10)
        .roll(1, 2)
        .reshape(len(q), 100, 100)
        .diagonal(dim1=1, dim2=2)
    )
    b2 = (
        normed.reshape(len(q), 100, 10, 10)
        .roll(1, 3)
        .reshape(len(q), 100, 100)
        .diagonal(dim1=1, dim2=2)
    )
    local = torch.cat([local, torch.stack([b1.real, b1.imag, b2.real, b2.imag], 1).float()], 1)
    global_feat = torch.cat(
        [q, ld.log10()[:, None], tr.log()[:, None], local.mean(2), local.std(2)], 1
    )
    return global_feat.float(), local.float().reshape(len(q), 11, 10, 10)


class Filter(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in ("scalar", "diag", "mix", "tight")
        self.mode = mode
        self.register_buffer("mu", torch.zeros(58))
        self.register_buffer("sd", torch.ones(58))
        freqs = torch.fft.fftfreq(10) * 2.0
        v, z = torch.meshgrid(freqs, freqs, indexing="ij")
        self.register_buffer(
            "coords", torch.stack([v, z, v.abs(), z.abs(), (v * v + z * z).sqrt()], 0)[None]
        )
        self.trunk = nn.Sequential(nn.Linear(58, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU())
        self.gain = nn.Linear(16, 2)
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)
        if mode != "scalar":
            self.stencil = nn.Sequential(
                nn.Conv2d(32, 24, 3, padding=1, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv2d(24, 24, 3, padding=1, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv2d(24, 10 if mode == "mix" else 2, 1),
            )
            nn.init.zeros_(self.stencil[-1].weight)
            nn.init.zeros_(self.stencil[-1].bias)

    def forward(self, g, local, h, ld):
        x = self.trunk(((g - self.mu) / self.sd).clamp(-4, 4))
        gain = self.gain(x)
        offset = 13.0 * torch.tanh(gain[:, 0] / 3.0)
        loading = (ld * 10.0 ** (2.4 * torch.tanh(gain[:, 1] / 2.0))).clamp(1.0e-8, 0.01)
        y = h
        if self.mode != "scalar":
            t = torch.cat(
                [
                    local,
                    self.coords.expand(len(x), -1, -1, -1),
                    x[:, :, None, None].expand(-1, -1, 10, 10),
                ],
                1,
            )
            w = self.stencil(t)
            p = h[:1].abs().square().sum(1, keepdim=True)
            p = p / p.sum(-1, keepdim=True).clamp_min(1e-30)
            # Project on the null space of coherent delay summation.
            z = h - h.sum(2, keepdim=True) * p
            b = fft(z).reshape(len(h), 10, 10, -1)
            if self.mode == "tight":
                # A 2x oversampled tight frame. Inverse is the restricted orthonormal adjoint.
                b = torch.fft.fft2(
                    z.reshape(len(h), 10, 10, -1), s=(20, 20), dim=(1, 2), norm="ortho"
                )
                wx = F.pad(w, (0, 1, 0, 1), mode="circular")
                w = F.interpolate(wx, size=(21, 21), mode="bilinear", align_corners=True)[
                    :, :, :20, :20
                ]
            scale = torch.polar(
                torch.exp(1.6 * torch.tanh(w[:, 0] / 2.0)), 1.2 * torch.tanh(w[:, 1] / 2.0)
            )
            delta = b * (scale[..., None] - 1.0)
            if self.mode == "mix":
                for j, (axis, step) in enumerate([(1, -1), (1, 1), (2, -1), (2, 1)]):
                    k = torch.complex(w[:, 2 + j * 2].tanh(), w[:, 3 + j * 2].tanh())
                    delta = delta + 0.10 * k[..., None] * b.roll(step, axis)
            delta = torch.fft.ifft2(delta, dim=(1, 2), norm="ortho")[:, :10, :10].reshape_as(h)
            y = h + delta
        return y * 10 ** (offset[:, None, None] / 20), loading
