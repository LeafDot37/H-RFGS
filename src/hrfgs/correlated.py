"""Replace independent angular scatterers by a correlated, positive semidefinite factor."""

import torch
from torch import nn
from .diffuse import Expanded, factor
from .aperture import manifold

MODES = ("continue", "coupled", "spectral", "long", "hybrid", "subcell")


def attach(op):
    nn.init.zeros_(op.weight)
    nn.init.zeros_(op.bias)
    return op


class Correlated(Expanded):
    def __init__(self, mode):
        assert mode in MODES
        super().__init__("deep")
        self.family = mode
        if mode == "subcell":
            self.offset = attach(nn.Conv2d(80, 2, 1))
            # A half-cell limit on each direction cosine. Element order matches manifold().
            y, x = torch.meshgrid(
                torch.arange(10).float() - 4.5, torch.arange(10).float() - 4.5, indexing="ij"
            )
            self.register_buffer(
                "positions", torch.stack([y, x], -1).reshape(1, 100, 2) * (0.1 * torch.pi)
            )
        if mode in ("coupled", "hybrid", "subcell"):
            self.near = attach(nn.Conv2d(80, 8, 1))
        if mode in ("spectral", "hybrid", "subcell"):
            self.attenuate = attach(nn.Conv2d(80, 1, 1))
        if mode in ("long",):
            self.receive = nn.Conv2d(80, 8, 1)
            self.excite = attach(nn.Conv2d(80, 8, 1))

    def forward(self, g, x, h, ld, v=None, e=None, code=None, p=None):
        if v is None:
            v, e, code, p = factor(h)
        b = len(h)
        ctx = self.scene(((g - self.mu) / self.sd).clamp(-4, 4))
        z = self.encoder(
            torch.cat(
                [
                    x,
                    self.coords.expand(b, -1, -1, -1),
                    ctx[:, :, None, None].expand(-1, -1, 20, 20),
                ],
                1,
            )
        )
        pooled = torch.cat([ctx, z.mean((2, 3)), z.std((2, 3))], 1)
        f = self.gain(ctx) + 1.8 * torch.tanh(self.adjust(pooled) / 2.0)
        scale = 10.0 ** (0.65 * torch.tanh(f[:, 0] / 3.0))
        load = (ld * 10.0 ** (-0.8 + 2.9 * torch.tanh(f[:, 1] / 2.0))).clamp(1.0e-10, 0.01)
        strength = 10.0 ** (-3.0 + 3.5 * torch.tanh(f[:, 2] / 3.0))
        cutoff = 10.0 ** (-5.0 + 2.0 * torch.tanh(f[:, 3:] / 3.0))
        power = self.local(z)[:, 0].flatten(1)
        weight = (10.0 * torch.tanh((power + 0.7 * x[:, 13].flatten(1)) / 3.0)).softmax(1)
        a = manifold(h.device).to(torch.complex64)
        if hasattr(self, "offset"):
            phase = self.positions @ (0.5 * torch.tanh(self.offset(z)).flatten(2))
            a = a[None] * torch.polar(torch.ones_like(phase), phase)
        aperture = v.mH @ a
        atoms = aperture
        if hasattr(self, "near"):
            # Each added wavefront may have coherent leakage from its four adjacent directions.
            # Keeping directions in the factor guarantees a nonnegative covariance.
            t = 0.35 * torch.tanh(self.near(z))
            u = torch.complex(t[:, ::2], t[:, 1::2]).flatten(2)
            dense = aperture.reshape(b, 100, 20, 20)
            for k, (axis, step) in enumerate([(2, 1), (2, -1), (3, 1), (3, -1)]):
                atoms = atoms + dense.roll(step, axis).flatten(2) * u[:, k : k + 1]
            atoms = atoms / (1.0 + u.abs().square().sum(1, keepdim=True)).sqrt()
        U = atoms * (strength[:, None, None] * weight[:, None, :]).sqrt()
        if hasattr(self, "receive"):
            # Factorized coupling between nonlocal paths, rank at most four.
            def basis(mod):
                a = mod(z).tanh()
                return (
                    torch.complex(a[:, ::2], a[:, 1::2]).flatten(2).transpose(1, 2)
                    * weight[:, :, None].sqrt()
                )

            c = basis(self.receive)
            d = basis(self.excite)
            U = U + 1.5 * (U @ c) @ d.mH
        eig = e.double()
        eig = eig * (0.015 + 0.985 * eig / (eig + cutoff))
        if hasattr(self, "attenuate"):
            # Project a learned angular reliability onto each received eigendirection.
            value = (4.5 * torch.tanh(self.attenuate(z) / 2.0)).flatten(2)
            a = (aperture.abs().square() @ value.transpose(1, 2)).squeeze(-1) * 0.25
            eig = eig * torch.exp(a.double())
        u = U.cdouble()
        d = u @ u.mH + torch.diag_embed(eig.clamp_min(1.0e-14))
        L = torch.linalg.cholesky(d)
        r = v @ (L.to(code.dtype) @ code)
        r = r - r.sum(-1, keepdim=True) * p
        y = h.sum(-1, keepdim=True) * p + r * h.norm(dim=(1, 2), keepdim=True)
        return y * scale[:, None, None], load
