"""Readouts use the same channel, with the project's training scalar and array conventions."""

from __future__ import annotations

import torch
from .operators import compute_angle_matrices, steering_vector, array_manifold_vector
from .operators import make_jet_lut, apply_jet
from .heads import cov


class SpectrumRenderer:
    """The antenna panel and display size follow the 300x200 official benchmark."""

    def __init__(self, device="cpu", *, engine="direct", loading="learned"):
        if engine not in ("direct", "lag"):
            raise ValueError("MVDR engine must be direct or lag")
        if loading not in ("learned", "fixed", "strict"):
            raise ValueError("MVDR loading must be learned, fixed or strict")
        self.engine = engine
        self.loading = loading
        self.device = torch.device(device)
        angles = compute_angle_matrices()

        def matrix(fn, dtype):
            value = fn(10, *angles).reshape(100, -1)
            return torch.as_tensor(value, dtype=dtype, device=self.device)

        self.cbf = matrix(steering_vector, torch.complex64)
        self.mvdr = matrix(array_manifold_vector, torch.complex128)
        self.lut = make_jet_lut(256).to(self.device)
        if engine == "lag":
            from .lags import LagScan

            self.fast_scan = LagScan(angles, self.mvdr)

    def relative_loading(self, link, weights=None):
        if self.loading == "learned":
            return link.loading_for(weights)
        return link.loading.new_tensor(1.0e-6 if self.loading == "fixed" else 0.0)

    def rgb(self, u):
        return (apply_jet(u, self.lut).clamp(0, 1) * 255).round().byte().permute(1, 2, 0)

    @torch.no_grad()
    def delay_maps(self, h, chunk=2048, relative_floor=1e-6):
        """Beamform each tap before taking power. Delays use absolute bin centres in ns.

        These are physical angle-delay estimates from H on the CBF angular grid.
        The released path-coloured Delay images use a separate encoding.
        """
        if h.shape != (100, 256) or not h.is_complex() or h.device != self.cbf.device:
            raise ValueError("Pass the rendered complex [100,256] channel on the renderer device")
        if chunk < 1 or not 0 <= relative_floor < 1:
            raise ValueError("Chunk must be positive and the power threshold must be in [0,1)")
        time = (torch.arange(256, device=h.device, dtype=h.real.dtype) + 0.5) * 0.5
        fields = []
        for a in self.cbf.split(chunk, dim=1):
            p = (a.mH @ h).abs().square() / 100.0
            total = p.sum(1)
            norm = p / total[:, None].clamp_min(1e-35)
            mean = norm @ time
            rms = (norm * (time[None] - mean[:, None]).square()).sum(1).clamp_min(0).sqrt()
            peak, index = p.max(1)
            fields.append(torch.stack([time[index], mean, rms, peak, total]))
        k, mu, r, pmax, energy = torch.cat(fields, dim=1).view(5, 200, 300)
        valid = pmax > pmax.max() * relative_floor
        ref = torch.where(valid, k, torch.inf).amin()
        excess = torch.where(valid, k - ref, 0.0)
        return dict(
            delay_peak_ns=k,
            delay_mean_ns=mu,
            delay_rms_ns=r,
            delay_excess_ns=excess,
            angle_energy=energy,
            delay_valid=valid,
        )

    @torch.no_grad()
    def render(self, link, weights=None):
        h = link.response(weights)
        if h.device != self.cbf.device:
            raise ValueError("The channel and renderer are on different devices")
        cb = (h.sum(1).conj() @ self.cbf).abs().view(200, 300)
        if self.loading == "strict":
            # SVD of H avoids squaring its condition number and does not
            # discard weak but nonzero modes or introduce a diagonal term.
            work = h.to(torch.complex128)
            kw = {"driver": "gesvd"} if work.is_cuda else {}
            u, s, _ = torch.linalg.svd(work, full_matrices=False, **kw)
            if s[-1] <= s[0] * max(h.shape) * torch.finfo(s.dtype).eps:
                raise ArithmeticError("Unregularized MVDR requires 100 independent receive modes")
            if self.engine == "direct":
                white = (u.mH @ self.mvdr) / s[:, None]
                den = white.abs().square().sum(0)
            else:
                den, _ = self.fast_scan.svd_denominator(u, s)
        else:
            r = cov(h)
            load = r.diagonal().real.mean().clamp_min(1e-38) * self.relative_loading(link, weights)
            lower = torch.linalg.cholesky(r + load * torch.eye(100, device=h.device, dtype=r.dtype))
            if self.engine == "direct":
                z = torch.linalg.solve_triangular(lower, self.mvdr, upper=False)
                den = z.abs().square().sum(0)
            else:
                den, _ = self.fast_scan.denominator(lower)
        mv_db = (-10 * den.clamp_min(1e-30).log10()).float().view(200, 300)
        lo, hi = link.reference_db
        mv = ((mv_db - lo) / (hi - lo)).clamp(0, 1)
        u = (cb - cb.min()) / (cb.max() - cb.min()).clamp_min(1e-12)
        pdp = h.abs().square().sum(0)
        return dict(
            h=h,
            cbf=u,
            cbf_raw=cb,
            mvdr=mv,
            mvdr_db=mv_db,
            delay_power=pdp,
            delay_bin_start_ns=torch.arange(len(pdp), device=h.device) * 0.5,
            cbf_rgb=self.rgb(u),
            mvdr_rgb=self.rgb(mv),
        )
