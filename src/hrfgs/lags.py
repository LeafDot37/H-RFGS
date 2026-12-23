"""Efficient MVDR evaluation on the half-wavelength square receive array.

For a plane wave, antenna pairs with the same displacement have identical
phase differences. Group the inverse covariance into 19 by 19 lag coefficients
before evaluating the 60,000 steering directions. Keep the standard triangular
solve for directions sensitive to rounding of the reference array manifold.
"""

from __future__ import annotations
import numpy as np
import torch
from .operators import tr38901_gain


class LagScan:
    def __init__(self, angles, reference, tolerance_db=0.001):
        if not 0 < tolerance_db <= 0.02:
            raise ValueError("Use a positive tolerance of at most .02 dB")
        self.tolerance_db = tolerance_db
        self.reference = reference
        self.fraction = 1.0 - 10.0 ** (-tolerance_db / 20.0)
        device = reference.device
        t, p = angles
        v = (np.sin(t) * np.sin(p)).astype(np.float64).ravel()
        w = np.cos(t).astype(np.float64).ravel()
        g = tr38901_gain(t, p).astype(np.float64).ravel()
        index = torch.arange(100, device=device)
        delta = lambda a: a[None, :] - a[:, None] + 9
        self.idx = (19 * delta(index // 10) + delta(index % 10)).flatten()
        phase = (1j * np.pi) * np.arange(-9, 10)[:, None]
        self.yy = torch.as_tensor(np.exp(phase * v[None, :]), device=device)
        self.zz = torch.as_tensor(np.exp(-phase * w[None, :]), device=device)
        self.g2 = torch.as_tensor(g * g, device=device)
        # Compute the discrepancy of the float32 reference once. Complex
        # exponentials are exact up to ordinary float64 arithmetic here.
        i = np.arange(100)
        y, z = i // 10 - 4.5, 4.5 - i % 10
        diff = []
        for j in range(0, len(v), 4096):
            sl = slice(j, j + 4096)
            phi = y[:, None] * v[None, sl] + z[:, None] * w[None, sl]
            ideal = g[None, sl] * np.exp(1j * np.pi * phi)
            delta_a = reference[:, sl] - torch.as_tensor(ideal, device=device)
            diff.append(delta_a.norm(dim=0))
        self.epsilon = torch.cat(diff)

    @torch.no_grad()
    def denominator(self, lower):
        """Return the denominator in float64 and indices recomputed by the original solve."""
        return self._evaluate(
            torch.cholesky_inverse(lower),
            lambda m: torch.linalg.solve_triangular(lower, m, upper=False),
        )

    @torch.no_grad()
    def svd_denominator(self, vectors, values):
        """Unregularized variant using every singular direction of the channel."""
        whitening = vectors.mH / values[:, None]
        return self._evaluate(whitening.mH @ whitening, lambda m: whitening @ m)

    def _evaluate(self, inv, solve):
        coef = inv.new_zeros(19 * 19)
        coef.index_add_(0, self.idx, inv.flatten())
        z = ((coef.view(19, 19) @ self.zz) * self.yy).sum(0).real * self.g2
        # ||L^{-1}(a_ref-a)|| <= sqrt(||R^{-1}||_F) ||a_ref-a||.
        # Include an extra reserve for cancellation in the trigonometric sum.
        norm = inv.norm()
        bound = self.epsilon * norm.sqrt() * z.clamp_min(0.0).sqrt() + 1.0e-9 * norm * self.g2
        reject = (~z.isfinite()) | (z <= 0) | (bound >= self.fraction * z)
        ids = torch.nonzero(reject).flatten()
        if ids.numel():
            for idx in ids.split(8192):
                q = solve(self.reference.index_select(1, idx))
                z[idx] = q.abs().square().sum(0)
        return z, ids
