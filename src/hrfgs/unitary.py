"""One unitary map for all elements of the TX array, learned from a unit isotropic probe.

The reference and target are predicted fields. No measured data enter this map.
A rank-two complex rotation gives the target direction on the isotropic residual.
On a whole delay block the transform also preserves per-element coherent sums.
"""

import torch


def iso_operator(h, target, mode="coherent"):
    """h[0] is the arbitrary-location isotropic reference. Other rows may be any TX channels.

    Returns the transformed complex transfer and a single amplitude gain. The gain
    is common to all TXs on this link. U is fixed once the reference is given.
    """
    if h.ndim != 3 or target.shape != h[:1].shape or not h.is_complex():
        raise ValueError(
            "expected complex channel [beams, receivers, taps] and one predicted target"
        )
    n, r, t = h.shape
    if mode not in ("coherent", "block", "tap", "exact", "power"):
        raise ValueError(mode)
    step = {"block": 32, "tap": 1}.get(mode, t)
    if t % step:
        raise ValueError("the delay block must divide the number of taps")
    # The QR-like construction only concerns two vectors per group.
    group = lambda a: a.reshape(len(a), r, t // step, step).transpose(1, 2)
    a = group(h.to(torch.complex128))
    b = group(target.to(torch.complex128))
    full = a[:1]
    scale = b.norm() / full.norm().clamp_min(1e-40)
    if mode == "power":
        scale = torch.ones_like(scale)
    projected = mode in ("coherent", "block", "power")
    if projected:
        # Use the same active mask for all array weights. No corrections before
        # geometric first arrival or in otherwise empty delay bins.
        mask = (full.abs().square().sum(2, keepdim=True) > 0).to(full.real.dtype)
        weight = mask / mask.sum(-1, keepdim=True).clamp_min(1)

        def residual(v):
            w = v * mask
            return w - w.sum(-1, keepdim=True) * weight

        x, y = residual(full), residual(b)
    else:
        x, y = full, b * full.abs().square().sum(2, keepdim=True).gt(0)

    def norm(v):
        return v.abs().square().sum((-2, -1), keepdim=True).sqrt()

    def ip(v, u):
        return (v.conj() * u).sum((-2, -1), keepdim=True)

    nx, ny = norm(x), norm(y)
    # Singleton active taps have no coherent-sum-preserving degrees of freedom.
    valid = (nx > 1e-10 * norm(full)) & (ny > 1e-10 * norm(b)) & (nx > 1e-32) & (ny > 1e-32)
    x = torch.where(valid, x / nx.clamp_min(1e-40), 0.0)
    y = torch.where(valid, y / ny.clamp_min(1e-40), 0.0)
    c = ip(x, y)
    v = y - x * c
    v = v - x * ip(x, v)
    s = norm(v)
    valid2 = s > 1e-8
    q = torch.where(valid2, v / s.clamp_min(1e-40), 0.0)
    c = torch.where(valid2, c, c / c.abs().clamp_min(1e-40))
    s = torch.where(valid2, s, 0.0)
    # [[c, -s], [s, conj(c)]] is unitary in the span of x and q.
    a0, a1 = ip(x, a), ip(q, a)
    result = a + x * ((c - 1) * a0 - s * a1) + q * (s * a0 + (c.conj() - 1) * a1)
    out = (scale * result.transpose(1, 2).reshape(n, r, t)).to(h.dtype)
    return out, scale.to(h.real.dtype)
