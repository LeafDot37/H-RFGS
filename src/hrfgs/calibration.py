"""Optional 4x4 antenna calibration with an exact zero-sum constraint.

The learned strengths depend on geometry and the reference field. None depend on
the requested complex beam. This keeps the full antenna-to-channel map linear.
"""

import torch
from torch import nn


def features(q, x, tau, direction, power, direct, gate, residual):
    k = len(x)
    p = power.clamp_min(1.0e-30)
    first, echo = p[1 : k + 1], p[k + 1 :]
    ref = direct.square().clamp_min(1.0e-25)

    def level(t):
        return (t / ref).log().clamp(-20, 12)

    local = torch.stack(
        [
            level(first),
            level(echo),
            (tau[1:] - tau[0]) * 0.05,
            (direction[1:] * direction[:1]).sum(-1),
        ],
        1,
    )
    glob = torch.stack(
        [
            gate,
            direct.clamp_min(1.0e-26).log(),
            level(residual.square()),
            level(first.sum()),
            level(echo.sum()),
        ]
    )
    return torch.cat([q, glob]), torch.cat([x, local], 1)


def mlp(n, k):
    return nn.Sequential(
        nn.Linear(n, 24), nn.SiLU(), nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, k)
    )


class PathCalibration(nn.Module):
    """Relative gains for direct, local reflections, paired echoes and Gaussian scatter."""

    def __init__(self):
        super().__init__()
        self.global_strength = nn.Parameter(torch.zeros(4))
        self.main = mlp(39, 4)
        self.path = mlp(34, 2)
        self.register_buffer("qm", torch.zeros(39))
        self.register_buffer("qs", torch.ones(39))
        self.register_buffer("xm", torch.zeros(34))
        self.register_buffer("xs", torch.ones(34))

    def forward(self, q, x, valid):
        v = self.global_strength + 0.65 * torch.tanh(
            self.main(((q - self.qm) / self.qs).clamp(-4, 4))
        )
        a = v[1:3] + 1.15 * torch.tanh(self.path(((x - self.xm) / self.xs).clamp(-4, 4)))
        path = (1.45 * torch.tanh(a / 1.45) * valid[:, None]).T
        return torch.cat(
            [0.55 * torch.tanh(v[:1]), path.flatten(), 1.55 * torch.tanh(v[3:] / 1.55)]
        ).exp()

    @staticmethod
    def components(h, q, feat, path, tau, valid, gate, amp, echo, pattern, direction):
        if h.shape != (17, 100, 256):
            raise ValueError("Path calibration needs one reference and a 4x4 panel")
        n = len(feat)
        b = torch.zeros((1 + 2 * n, 256, 100), device=h.device, dtype=h.dtype)
        k = (tau * 2.0).floor().long().clamp(0, 255)
        j = torch.arange(n + 1, device=h.device)
        b[j, k] = torch.cat([gate[None], amp])[:, None] * path
        e = echo[:, None] * (0.5**0.5) * path[1:]
        b[j[1:] + n, (k[1:] + 1).clamp_max(255)] = e
        b[j[1:] + n, (k[1:] + 2).clamp_max(255)] -= e
        pat = torch.cat([pattern, pattern[:, 1:]], 1)
        b = b.transpose(1, 2).contiguous()
        power = b.abs().square().sum((1, 2))
        basis = b.flatten(1)
        residual = h - (pat @ basis).view_as(h)
        g, x = features(q, feat, tau, direction, power, path[0].norm(), gate, residual[0].norm())
        return g, x, pat, basis, residual

    def apply_array(self, h, q, feat, path, tau, valid, gate, amp, echo, pattern, direction,
                    *, trace=None):
        g, x, pat, basis, residual = self.components(
            h, q, feat, path, tau, valid, gate, amp, echo, pattern, direction
        )
        coef = self(g, x, valid)
        proposal = ((pat[1:] * coef[:-1]) @ basis).reshape_as(h[1:]) + coef[-1] * residual[1:]
        if trace is not None:
            trace["proposal"] = proposal
        return protect_coherent(h, proposal), coef


def protect_coherent(h, proposal):
    """Restore each antenna's delay sum using the reference power profile."""
    profile = h[0].abs().square().sum(0)
    total = profile.sum()
    p = torch.where(
        total > 1.0e-35,
        profile / total.clamp_min(1.0e-35),
        torch.full_like(profile, 1.0 / len(profile)),
    )
    delta = proposal - h[1:]
    diff = delta - delta.sum(-1, keepdim=True) * p
    return torch.cat([h[:1], h[1:] + diff])
