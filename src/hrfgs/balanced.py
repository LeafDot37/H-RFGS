"""Lift an estimated spatial covariance to one linear 4 x 4 channel for arbitrary complex beams.

All seventeen probes are computed from geometry and the model. No transmit
weight or receiver measurement is used while building the link.
"""

import torch
from .aperture import geometry_map, describe_dense, support
from .heads import describe


def time_residual_fit(reference, basis, target):
    """Closest delay residual to target with fixed antenna Gram and coherent sums.

    The solve uses a tall thin QR and a small polar decomposition. The auxiliary
    isotropic probe defines the support and is excluded from the antenna Gram.
    """
    a = basis.cdouble()
    b = target.cdouble()
    mask = reference.abs().square().sum(0) > 0
    p = mask.double() / mask.sum().clamp_min(1)

    def residual(x):
        x = x * mask
        return x - x.sum(-1, keepdim=True) * p

    r = residual(a)
    x = r.flatten(1).T
    y = residual(b).flatten(1).T
    lam, v = torch.linalg.eigh(x.mH @ x)
    ok = lam > lam[-1].clamp_min(1.0e-30) * 1.0e-12
    if not ok.any():
        return basis
    v = v[:, ok]
    s = lam[ok].sqrt()
    q, r0 = torch.linalg.qr((y @ v) * s[None], mode="reduced")
    u, e, vt = torch.linalg.svd(r0, full_matrices=False)
    if e[-1] < e[0] * 1.0e-13 or e[-1] <= 0:
        return basis
    z = q @ (((u @ vt) * s[None]) @ v.mH)
    return (a - r + residual(z.T.reshape_as(a))).to(basis.dtype)


def beam_frame(basis):
    """Unitary 2-D DFT plus the channel's predicted power-optimal excitation."""
    flat = basis.flatten(1).cdouble()
    v = torch.linalg.eigh(flat.conj() @ flat.T)[1][:, -1]
    v = v * torch.exp(-1j * v[v.abs().argmax()].angle())
    j = torch.arange(4, dtype=torch.float64, device=basis.device)
    d = torch.exp(-2j * torch.pi * j[:, None] * j[None] / 4) / 2.0
    return torch.kron(d, d).to(basis.dtype), v[None].to(basis.dtype)


def synthesize(reference, basis, d, e, dft_target, principal_target):
    """Joint least-squares target on the estimated DFT frame and its principal probe."""
    dft = (d @ basis.flatten(1)).reshape_as(basis)
    target = dft_target + ((e @ d.mH).mH @ principal_target.flatten(1)).reshape_as(dft_target)
    z = time_residual_fit(reference, dft, target)
    return (d.mH @ z.flatten(1)).reshape_as(basis)


@torch.no_grad()
def balance(net, scene, tx, rx, q, h, ld, pattern, target):
    """Return antenna channels, common amplitude gain and a positive loading matrix."""
    if h.shape != (17, 100, 256) or len(pattern) != 17:
        raise ValueError("The balanced projection uses a 4 x 4 TX panel")

    def norm(x):
        return x.norm(dim=(-1, -2), keepdim=True).clamp_min(1e-27)

    def leg(v):
        return v.direction, v.distance, v.incidence, v.blockage, v.carrier

    d, e = beam_frame(h[1:])
    gain = (norm(target) / norm(h[:1])).squeeze()
    t, r = leg(tx), leg(rx)

    def evaluate(mat):
        hm = (mat @ h[1:].flatten(1)).reshape(len(mat), 100, 256)
        reg = ld.expand(len(mat))
        g, _ = describe(q[None].expand(len(mat), -1), hm, reg)
        hm_features = describe_dense(hm, reg)
        illumination = mat @ pattern[1:]

        def optical_map(v):
            args = scene.area_factor, (*t[:-1], t[-1] * v), r, q[28], q[29], (q[3] * 3).exp()
            flux = geometry_map(*args)
            if getattr(net, "features_mode", None) == "joint":
                return torch.cat([flux, support(*args)])
            return flux

        maps = torch.stack([optical_map(v) for v in illumination])
        y, l = net(g, torch.cat([hm_features, maps], 1), hm, reg)
        return y * (norm(hm) / norm(y)), l

    y, loading = evaluate(d)
    a, _ = evaluate(e)
    z = synthesize(h[0], h[1:], d, e, y, a)
    ld_q = (d.T * loading[None]) @ d.conj()
    return torch.cat([h[:1], z]) * gain, gain, ld_q
