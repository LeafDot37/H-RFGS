"""Coherent component prediction on a fixed physical delay support.
Predict one complex adjustment per propagation component, frequency cell, or both.
"""

import torch
from torch import nn


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, b), nn.SiLU(), nn.Linear(b, c))


def zero(m):
    nn.init.zeros_(m.weight)
    nn.init.zeros_(m.bias)


class Coherent(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in ("scalar", "gate", "phase", "aperture", "joint")
        self.mode = mode
        self.register_buffer("gm", torch.zeros(63))
        self.register_buffer("gs", torch.ones(63))
        self.register_buffer("xm", torch.zeros(36))
        self.register_buffer("xs", torch.ones(36))
        self.global_head = mlp(63, 48, 16)
        self.components = nn.Linear(16, 6)
        zero(self.components)
        if mode in ("gate", "phase", "joint"):
            self.path = mlp(52, 48, 2)
            zero(self.path[-1])
        if mode in ("aperture", "joint"):
            self.map = nn.Sequential(
                nn.Conv2d(35 + 16 + 3, 48, 3, padding=1, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv2d(48, 48, 3, padding=2, dilation=2, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv2d(48, 32, 3, padding=1, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv2d(32, 2, 1),
            )
            zero(self.map[-1])

    def init_stats(self, d):
        self.gm.copy_(d["g"].mean(0))
        self.gs.copy_(d["g"].std(0).clamp_min(0.025))
        z = d["x"][d["valid"]]
        self.xm.copy_(z.mean(0))
        self.xs.copy_(z.std(0).clamp_min(0.025))

    def forward(self, d):
        q = self.global_head(((d["g"] - self.gm) / self.gs).clamp(-4, 4))
        base = self.components(q).reshape(-1, 3, 2)
        n = len(q)
        path_count = d["x"].size(1)
        updates = base[:, 1:2].expand(-1, path_count, -1)
        if hasattr(self, "path"):
            x = ((d["x"] - self.xm) / self.xs).clamp(-4, 4)
            updates = updates + self.path(
                torch.cat([x, q[:, None, :].expand(-1, path_count, -1)], -1)
            )
        amp = torch.cat([base[:, :1], updates, base[:, 2:]], 1)
        gain = torch.exp(1.65 * torch.tanh(amp[:, :, 0] / 1.65))
        phase = (
            2.0 * torch.tanh(amp[:, :, 1] / 2.0)
            if self.mode in ("joint", "phase")
            else torch.zeros_like(gain)
        )
        u = torch.polar(gain, phase) - 1.0
        dx = (u[..., None] * d["path"]).sum(1)
        if hasattr(self, "map"):
            a = d["c"].reshape(n, 10, 10)
            b = torch.fft.fft2(a, s=(20, 20), norm="ortho")
            power = b.abs() / b.abs().square().mean((1, 2), keepdim=True).sqrt().clamp_min(1.0e-15)
            r = torch.stack(
                [
                    power,
                    power.clamp_min(1.0e-6).log() * 0.25,
                    power / power.amax((1, 2), keepdim=True).clamp_min(1e-9),
                ],
                1,
            )
            local = torch.cat([d["local"], r, q[:, :, None, None].expand(-1, -1, 20, 20)], 1)
            g = self.map(local)
            w = torch.polar(
                torch.exp(2.0 * torch.tanh(g[:, 0] / 2.0)), 1.2 * torch.tanh(g[:, 1] / 2.0)
            )
            dx = dx + torch.fft.ifft2((w - 1.0) * b, norm="ortho")[:, :10, :10].reshape(n, 100)
        return dx


def refine(net, g, aperture, raw, h, feat, path, tau, valid, gate, amp):
    """Map predicted corrections to a common change of delay coordinates."""
    c = (h[:1] / h[:1].norm().clamp_min(1.0e-25)).sum(-1)
    raw = raw[:1]
    feat, path, tau, valid, gate, amp = [x[None] for x in (feat, path, tau, valid, gate, amp)]
    ref = raw.norm(dim=(1, 2)).clamp_min(1.0e-25)
    p = path / ref[:, None, None]
    spec = p[:, 1:] * amp[:, :, None]
    los = p[:, :1] * gate[:, None, None]
    rem = c[:, None] - los - spec.sum(1, keepdim=True)
    T = torch.cat([los, spec, rem], 1)
    # Per-path features include relative visibility and agreement with the predicted coherent field.
    u = p / p.norm(dim=-1, keepdim=True).clamp_min(1.0e-22)
    u = u[:, 1:]
    alignment = (u.conj() * c[:, None]).sum(2) / c.norm(dim=1, keepdim=True).clamp_min(1.0e-24)
    local = torch.stack(
        [
            amp.abs().log().clamp(-12.0, 6.0),
            p[:, 1:].norm(dim=-1).log().clamp(-12.0, 6.0),
            spec.norm(dim=-1).log().clamp(-12.0, 6.0),
            (tau[:, 1:] - tau[:, :1]) / 40.0,
            alignment.real,
            alignment.imag,
        ],
        -1,
    )
    g2 = torch.cat(
        [
            g,
            torch.stack(
                [
                    gate,
                    los[:, 0].norm(dim=-1),
                    spec.sum(1).norm(dim=-1),
                    rem[:, 0].norm(dim=-1),
                    c.norm(dim=-1),
                ],
                1,
            ),
        ],
        1,
    )
    d = dict(g=g2, path=T, x=torch.cat([feat, local], -1), valid=valid, c=c)
    d["local"] = aperture
    delta = net(d)
    return rotate_time(h, delta)


def rotate_time(h, delta):
    # h = [N_ant,100,256]. Use the first reference channel for a common unitary on all antenna columns.
    a = h[:1].cdouble()
    active = a.abs().sum(1, keepdim=True) > 0
    count = active.sum(-1, keepdim=True).double().clamp_min(1.0)
    x = active / count.sqrt()
    n = a / a.norm().clamp_min(1e-25)
    r = n - n.sum(-1, keepdim=True) * active / count
    R = r @ r.mH
    eye = torch.eye(100, device=a.device, dtype=a.dtype)
    d = r.mH @ torch.linalg.solve(R + 0.00018 * eye, delta.reshape(1, 100, 1).cdouble())
    d = d.transpose(1, 2)
    d = d - x * (x * d).sum(-1, keepdim=True)
    mag = d.norm(dim=-1, keepdim=True)
    v = d / mag.clamp_min(1e-35)
    rate = mag / count.sqrt()
    ratio = rate / (1.0 + rate.square() / 0.35**2).sqrt()
    cs = (1 + ratio.square()).rsqrt()
    sn = cs * ratio
    z = h.cdouble()
    ax = (z * x).sum(-1, keepdim=True)
    av = (z * v).sum(-1, keepdim=True)
    y = z + ((cs - 1.0) * ax + sn * av) * x + (-sn * ax + (cs - 1.0) * av) * v.conj()
    return y.to(h.dtype), cs.squeeze()
