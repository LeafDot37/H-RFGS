"""Multi-stage training pipeline starting from frozen physical 3D Gaussians.

Stages:
  1. ``support``     : Convert raw physical 3DGS (.ply / .pth / .npz) into *.field.npz.
  2. ``base``        : Train ``WT8_point.pt`` (TransportHead('amplitude')) on base/wide links.
  3. ``iso_filter``  : Train ``V20_plain_12000.pt`` (Correlated('hybrid')) with coherent projection.
  4. ``iso_energy``  : Train ``V22_energy.pt`` (DelayTransport) for calibrated delay & gain.
  5. ``panel``       : Train ``P19_joint.pt`` (PathCalibration) and ``P26_set_2.pt`` (Correlated('hybrid'))
                       for balanced orthogonal 4x4 panel projection and beam selection (w / w').
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from .aperture import features_at_link
from .balanced import balance
from .calibration import PathCalibration
from .correlated import Correlated
from .energy import DelayTransport, inputs as energy_inputs, pd as delay_power, twist
from .field import FieldModel, Panel
from .heads import TransportHead, cov, describe
from .operators import array_manifold_vector, compute_angle_matrices, element_positions, steering_vector
from .support import build_support
from .unitary import iso_operator


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cbf_matrix(stride: int, device: str | torch.device) -> torch.Tensor:
    th, ph = compute_angle_matrices()
    s = steering_vector(10, th[::stride, ::stride], ph[::stride, ::stride])
    return torch.as_tensor(s.reshape(100, -1), device=device, dtype=torch.complex64)


def _mvdr_matrix(stride: int, device: str | torch.device) -> torch.Tensor:
    th, ph = compute_angle_matrices()
    a = array_manifold_vector(10, th[::stride, ::stride], ph[::stride, ::stride])
    return torch.as_tensor(a.reshape(100, -1), device=device, dtype=torch.complex64)


def _load_sample(data_dir: Path, row: dict) -> dict[str, np.ndarray]:
    with ZipFile(data_dir / row["archive"]) as zf:
        raw = zf.read(row["member"])
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Checksum mismatch on {row['member']}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _collect_records(data_dir: Path, families_and_splits: list[tuple[str, set[str]]], limit: int | None) -> list[dict]:
    rows: list[dict] = []
    seen = set()
    for fam, splits in families_and_splits:
        idx_path = data_dir / "index" / f"{fam}.csv"
        if not idx_path.is_file():
            continue
        with idx_path.open(encoding="utf-8", newline="") as fp:
            for r in csv.DictReader(fp):
                key = (int(r["tx_id"]), r["view"])
                if r["split"] in splits and key not in seen and (data_dir / r["archive"]).is_file():
                    seen.add(key)
                    rows.append(r)
                    if limit is not None and len(rows) >= limit:
                        return rows
    return rows


def _sparse_to_channel(x: np.ndarray, idx: np.ndarray, device: torch.device) -> torch.Tensor:
    h = torch.zeros((100, 256), dtype=torch.complex64, device=device)
    taps = torch.as_tensor((idx.astype(np.int64) // 5).clip(0, 255), device=device)
    vals = torch.as_tensor(x, dtype=torch.complex64, device=device)
    h.index_add_(1, taps, vals)
    return h


def _mvdr_db(h: torch.Tensor, amat: torch.Tensor, loading: torch.Tensor) -> torch.Tensor:
    r = cov(h).to(torch.complex128)
    tr = r.diagonal().real.sum().clamp_min(1.0e-30)
    eye = torch.eye(100, dtype=torch.complex128, device=h.device)
    r_reg = r + (loading.to(torch.float64) * tr / 100.0) * eye
    inv_r = torch.cholesky_inverse(torch.linalg.cholesky(r_reg))
    aa = amat.to(torch.complex128)
    left = inv_r @ aa
    denom = (aa.conj() * left).sum(0).real.clamp_min(1.0e-30)
    return 10.0 * torch.log10(1.0 / denom)


def _save_atomic(payload: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def _spectral_loss(
    h_pred: torch.Tensor,
    h_gt: torch.Tensor,
    loading: torch.Tensor,
    bm: torch.Tensor,
    mm: torch.Tensor,
    db_gt: torch.Tensor | None = None,
    ref_range: tuple[float, float] = (-144.03, -42.36),
) -> torch.Tensor:
    c_pred = (h_pred.sum(-1).conj() @ bm).abs()
    c_gt = (h_gt.sum(-1).conj() @ bm).abs()
    c_pred = c_pred / c_pred.max().clamp_min(1.0e-12)
    c_gt = c_gt / c_gt.max().clamp_min(1.0e-12)
    l_cb = F.l1_loss(c_pred, c_gt)

    r_pred = cov(h_pred)
    r_gt = cov(h_gt)
    rn_p = r_pred / r_pred.norm().clamp_min(1.0e-28)
    rn_g = r_gt / r_gt.norm().clamp_min(1.0e-28)
    l_cov = (rn_p - rn_g).abs().square().sum().real.sqrt()

    lo, hi = ref_range
    if db_gt is None:
        db_target = ((_mvdr_db(h_gt, mm, torch.tensor(1e-6, device=h_gt.device)) - lo) / (hi - lo)).clamp(0, 1)
    else:
        db_target = ((db_gt.flatten() - lo) / (hi - lo)).clamp(0, 1)
    db_p = ((_mvdr_db(h_pred, mm, loading) - lo) / (hi - lo)).clamp(0, 1)
    l_mv = F.l1_loss(db_p, db_target)

    p_pred = delay_power(h_pred)
    p_gt = delay_power(h_gt)
    l_pow = (torch.log10(p_pred.sum().clamp_min(1e-30)) - torch.log10(p_gt.sum().clamp_min(1e-30))).abs()
    cdf_p = (p_pred / p_pred.sum().clamp_min(1e-30)).cumsum(0)
    cdf_g = (p_gt / p_gt.sum().clamp_min(1e-30)).cumsum(0)
    l_w1 = 0.5 * (cdf_p - cdf_g).abs().sum() / 64.0
    return l_cov + l_cb + l_mv + 0.2 * l_pow + 0.2 * l_w1


def train_base(
    geometry: Path,
    data_dir: Path,
    output: Path,
    *,
    steps: int = 8000,
    limit: int | None = None,
    lr: float = 0.003,
    device: str = "cpu",
    seed: int = 20261215,
) -> Path:
    """Stage 1: Train ``WT8_point.pt`` starting from physical Gaussians."""
    torch.manual_seed(seed)
    dest = output / "WT8_point.pt"
    rows = _collect_records(
        data_dir, [("wide", {"train"}), ("base", {"train"}), ("axes", {"train_rx", "train_tx", "train_both"})], limit
    )
    if not rows:
        raise RuntimeError("No training records found under labels/{wide,base,axes}")

    # Create seed checkpoint so FieldModel can manage OpticalScene and feature extraction.
    head = TransportHead("amplitude").to(device)
    seed_ck = {
        "config": {"name": "WT8_point", "mode": "amplitude", "scene": "clean", "coverage": "wide",
                   "point": True, "stride": 6, "seed": seed, "steps": steps, "lr": lr},
        "state": head.state_dict(),
        "ref": (-144.03012084960938, -42.35906219482422),
        "training": [(int(r["tx_id"]), r["view"]) for r in rows],
        "base": "visual-30000",
    }
    _save_atomic(seed_ck, dest)
    model = FieldModel(geometry, dest, device=device)

    # Precompute normalization statistics on a representative subset.
    q_list, f_list = [], []
    for r in rows[: min(64, len(rows))]:
        z = _load_sample(data_dir, r)
        rx_yaw = float(z["angle"])
        q_i, f_i, _ = model.illuminate(z["tx"], Panel())._propagate(
            model.receiver(z["xyz"], rx_yaw), stage="features"
        )
        q_list.append(q_i)
        f_list.append(f_i)
    q_cat = torch.stack(q_list)
    f_cat = torch.cat(f_list, dim=0)
    model.head.mu.copy_(q_cat.mean(0))
    model.head.sd.copy_(q_cat.std(0).clamp_min(0.05))
    model.head.pmu.copy_(f_cat.mean(0))
    model.head.psd.copy_(f_cat.std(0).clamp_min(0.05))

    bm, mm = _cbf_matrix(6, device), _mvdr_matrix(6, device)
    model.head.train()
    point_params = list(model.head.point.parameters())
    other_params = [p for n, p in model.head.named_parameters() if not n.startswith("point.")]
    opt = torch.optim.AdamW(
        [{"params": other_params, "lr": lr}, {"params": point_params, "lr": lr * 0.5}],
        weight_decay=0.02,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1), eta_min=1e-4)
    rng = np.random.default_rng(seed)

    t0 = time.monotonic()
    for step in range(1, steps + 1):
        r = rows[int(rng.integers(len(rows)))]
        z = _load_sample(data_dir, r)
        stride = int(z["stride"]) if "stride" in z else 1
        rx_node = model.receiver(z["xyz"], float(z["angle"]))
        tx_field = model.illuminate(z["tx"], Panel())
        h, ld, _, _, _, _ = tx_field._propagate(rx_node, stage="base_training")
        h_gt = _sparse_to_channel(z["x"], z["idx"], torch.device(device))
        bm_s = _cbf_matrix(stride, device) if stride != 6 else bm
        mm_s = _mvdr_matrix(stride, device) if stride != 6 else mm
        db_gt = torch.as_tensor(z["db"], device=device, dtype=torch.float32) if "db" in z else None
        loss = _spectral_loss(h[0], h_gt, ld, bm_s, mm_s, db_gt, model.scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"[Stage 1/base] step {step}/{steps} loss={float(loss):.4f} ({time.monotonic()-t0:.1f}s)", flush=True)

    seed_ck["state"] = {k: v.cpu() for k, v in model.head.state_dict().items()}
    return _save_atomic(seed_ck, dest)


def train_iso_filter(
    geometry: Path,
    base_ckpt: Path,
    data_dir: Path,
    output: Path,
    *,
    steps: int = 12000,
    limit: int | None = None,
    lr: float = 2.6e-4,
    device: str = "cpu",
    seed: int = 192026,
) -> Path:
    """Stage 2: Train ``V20_plain_12000.pt`` with orthogonal coherent projection."""
    torch.manual_seed(seed)
    dest = output / "V20_plain_12000.pt"
    rows = _collect_records(data_dir, [("axes", {"train_rx", "train_tx", "train_both"}), ("base", {"train"})], limit)
    if not rows:
        raise RuntimeError("No training records found for iso_filter")

    parent_sha = _sha256(base_ckpt)
    base_ck = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    net = Correlated("hybrid").to(device)
    cfg = {
        "projection": "coherent", "base": base_ck["config"]["name"], "mode": "hybrid",
        "stride": 6, "batch": 1, "seed": seed, "lr": lr, "prefix": "V20",
        "steps": steps, "name": "V20_plain_12000", "objective": "plain",
    }
    ck = {"config": cfg, "state": net.state_dict(), "training": [(int(r["tx_id"]), r["view"]) for r in rows],
          "ref": base_ck["ref"], "parent": parent_sha}
    _save_atomic(ck, dest)
    model = FieldModel(geometry, base_ckpt, device=device)

    # Init global stats from frozen base outputs.
    g_feats = []
    with torch.no_grad():
        for r in rows[: min(64, len(rows))]:
            z = _load_sample(data_dir, r)
            rx_node = model.receiver(z["xyz"], float(z["angle"]))
            tf = model.illuminate(z["tx"], Panel())
            h, ld, _, _, _, _ = tf._propagate(rx_node, stage="base_training")
            q_i, _, _ = tf._propagate(rx_node, stage="features")
            g_i, _ = describe(q_i[None], h[:1], ld[None])
            g_feats.append(g_i)
    g_cat = torch.cat(g_feats, 0)
    net.init_stats(g_cat)

    # Attach live Correlated filter for gradient optimization.
    model.filter = net
    model.projection = "coherent"
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1), eta_min=5e-5)
    rng = np.random.default_rng(seed)
    t0 = time.monotonic()

    feature_mode = getattr(net, "features_mode", net.mode)
    for step in range(1, steps + 1):
        r = rows[int(rng.integers(len(rows)))]
        z = _load_sample(data_dir, r)
        stride = int(z["stride"]) if "stride" in z else 1
        rx_node = model.receiver(z["xyz"], float(z["angle"]))
        tf = model.illuminate(z["tx"], Panel())
        with torch.no_grad():
            h_raw, ld_base, _, _, _, _ = tf._propagate(rx_node, stage="base_training")
            q_i, _, _ = tf._propagate(rx_node, stage="features")
            g_i, _ = describe(q_i[None], h_raw[:1], ld_base[None])
            feat_i = features_at_link(feature_mode, model.scene, tf.incident, rx_node.leg, q_i, h_raw, ld_base)
        target, reg = net(g_i, feat_i, h_raw[:1], ld_base[None])
        h_out, _ = iso_operator(h_raw, target, "coherent")
        h_gt = _sparse_to_channel(z["x"], z["idx"], torch.device(device))
        bm = _cbf_matrix(stride, device)
        mm = _mvdr_matrix(stride, device)
        db_gt = torch.as_tensor(z["db"], device=device, dtype=torch.float32) if "db" in z else None
        loss = _spectral_loss(h_out[0], h_gt, reg[0], bm, mm, db_gt, model.scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"[Stage 2/iso_filter] step {step}/{steps} loss={float(loss):.4f} ({time.monotonic()-t0:.1f}s)", flush=True)

    ck["state"] = {k: v.cpu() for k, v in net.state_dict().items()}
    return _save_atomic(ck, dest)


def train_iso_energy(
    geometry: Path,
    base_ckpt: Path,
    filter_ckpt: Path,
    data_dir: Path,
    output: Path,
    *,
    steps: int = 4000,
    limit: int | None = None,
    lr: float = 8e-4,
    device: str = "cpu",
    seed: int = 22122026,
) -> Path:
    """Stage 3: Train ``V22_energy.pt`` (DelayTransport) on frozen V20 predictions."""
    torch.manual_seed(seed)
    dest = output / "V22_energy.pt"
    rows = _collect_records(data_dir, [("axes", {"train_rx", "train_tx", "train_both"})], limit)
    if not rows:
        raise RuntimeError("No training records found under labels/axes for iso_energy")

    model = FieldModel(geometry, base_ckpt, filter_ckpt, device=device)
    filter_ck = torch.load(filter_ckpt, map_location="cpu", weights_only=True)
    filter_sha = _sha256(filter_ckpt)

    z_feats = []
    with torch.no_grad():
        for r in rows[: min(64, len(rows))]:
            s = _load_sample(data_dir, r)
            rx_node = model.receiver(s["xyz"], float(s["angle"]))
            g_i, feat_i, raw, h, ld = model.illuminate(s["tx"], Panel())._propagate(rx_node, stage="before_energy")
            zi, _, _ = energy_inputs(g_i, feat_i, raw, h, ld[None])
            z_feats.append(zi)
    z_cat = torch.cat(z_feats, 0)
    dim = int(z_cat.shape[1])
    net = DelayTransport(dim).to(device)
    net.mu.copy_(z_cat.mean(0))
    net.sd.copy_(z_cat.std(0).clamp_min(1e-4))
    net.train()

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1), eta_min=4e-5)
    rng = np.random.default_rng(seed)
    t0 = time.monotonic()

    for step in range(1, steps + 1):
        r = rows[int(rng.integers(len(rows)))]
        s = _load_sample(data_dir, r)
        rx_node = model.receiver(s["xyz"], float(s["angle"]))
        with torch.no_grad():
            g_i, feat_i, raw, h, ld = model.illuminate(s["tx"], Panel())._propagate(rx_node, stage="before_energy")
            zi, li, vec = energy_inputs(g_i, feat_i, raw, h, ld[None])
        db_pred, amp = net(zi, li)
        h_twist = twist(h, li[:, 0], vec, amp)
        p_out = delay_power(h_twist[0])
        h_gt = _sparse_to_channel(s["x"], s["idx"], torch.device(device))
        p_gt = delay_power(h_gt)
        db_true = 10.0 * torch.log10(p_gt.sum().clamp_min(1e-30) / delay_power(h[0]).sum().clamp_min(1e-30))
        l_pow = F.smooth_l1_loss(db_pred[0], db_true)
        cdf_p = (p_out / p_out.sum().clamp_min(1e-30)).cumsum(0)
        cdf_g = (p_gt / p_gt.sum().clamp_min(1e-30)).cumsum(0)
        l_w1 = 0.5 * (cdf_p - cdf_g).abs().sum()
        loss = l_w1 + 0.1 * l_pow
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"[Stage 3/iso_energy] step {step}/{steps} loss={float(loss):.4f} ({time.monotonic()-t0:.1f}s)", flush=True)

    cfg = {
        "name": "V22_energy", "source": filter_ck["config"]["name"], "source_sha": filter_sha,
        "seed": seed, "steps": steps, "dim": dim, "lr": lr, "batch": 1,
        "selection": "dev", "duration": "fixed", "arms": ["base", "uniform", "dominant", "delay", "both"],
    }
    ck = {"config": cfg, "state": {k: v.cpu() for k, v in net.state_dict().items()},
          "training": [(int(r["tx_id"]), r["view"]) for r in rows],
          "ref": filter_ck["ref"], "parent": filter_sha}
    return _save_atomic(ck, dest)


def train_panel(
    geometry: Path,
    base_ckpt: Path,
    data_dir: Path,
    output: Path,
    *,
    cal_steps: int = 1800,
    panel_steps: int = 1536,
    limit: int | None = None,
    device: str = "cpu",
    seed: int = 252026,
) -> tuple[Path, Path]:
    """Stage 4: Train ``P19_joint.pt`` and ``P26_set_2.pt`` for balanced 4x4 panel projection."""
    torch.manual_seed(seed)
    cal_dest = output / "P19_joint.pt"
    panel_dest = output / "P26_set_2.pt"
    rows = _collect_records(data_dir, [("axes", {"train_rx", "train_tx", "train_both"})], limit)
    if not rows:
        raise RuntimeError("No training records found under labels/axes for panel training")

    parent_sha = _sha256(base_ckpt)
    base_ck = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    model = FieldModel(geometry, base_ckpt, device=device)

    # 4a. P19_joint PathCalibration
    cal = PathCalibration().to(device)
    gs, xs, vs = [], [], []
    with torch.no_grad():
        for r in rows[: min(64, len(rows))]:
            s = _load_sample(data_dir, r)
            panel = Panel(4, 4, "tr38901", float(s["yaw"]))
            rx_node = model.receiver(s["xyz"], float(s["angle"]))
            h, q_f, feat, path, tau, valid, gate, amp, echo, pat, refl = model.illuminate(s["tx"], panel)._propagate(
                rx_node, stage="path_training"
            )
            gi, xi, _, _, _ = PathCalibration.components(h, q_f, feat, path, tau, valid, gate, amp, echo, pat, refl)
            gs.append(gi); xs.append(xi); vs.append(valid)
    g_cat, x_cat, v_cat = torch.stack(gs), torch.cat(xs), torch.cat(vs)
    cal.qm.copy_(g_cat.mean(0)); cal.qs.copy_(g_cat.std(0).clamp_min(0.025))
    if v_cat.any():
        cal.xm.copy_(x_cat[v_cat].mean(0)); cal.xs.copy_(x_cat[v_cat].std(0).clamp_min(0.025))

    cal.train()
    opt_c = torch.optim.AdamW(cal.parameters(), lr=0.003, weight_decay=0.005)
    rng = np.random.default_rng(seed)
    t0 = time.monotonic()
    for step in range(1, cal_steps + 1):
        r = rows[int(rng.integers(len(rows)))]
        s = _load_sample(data_dir, r)
        panel = Panel(4, 4, "tr38901", float(s["yaw"]))
        rx_node = model.receiver(s["xyz"], float(s["angle"]))
        with torch.no_grad():
            h, q_f, feat, path, tau, valid, gate, amp, echo, pat, refl = model.illuminate(s["tx"], panel)._propagate(
                rx_node, stage="path_training"
            )
        h_cal, _ = cal.apply_array(h, q_f, feat, path, tau, valid, gate, amp, echo, pat, refl)
        flat = h_cal[1:].flatten(1).to(torch.complex128)
        q_pred = flat.conj() @ flat.T
        q_true = torch.as_tensor(s["q1"], device=device, dtype=torch.complex128)
        un = q_pred / q_pred.diagonal().real.sum().clamp_min(1e-26)
        vn = q_true / q_true.diagonal().real.sum().clamp_min(1e-26)
        loss = (un - vn).abs().square().sum().sqrt()
        opt_c.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cal.parameters(), 1.0, error_if_nonfinite=True)
        opt_c.step()
        if step == 1 or step % 100 == 0 or step == cal_steps:
            print(f"[Stage 4a/P19_joint] step {step}/{cal_steps} loss={float(loss):.4f} ({time.monotonic()-t0:.1f}s)", flush=True)

    cal.eval()
    _save_atomic(
        {
            "config": {"mode": "joint", "seed": seed, "steps": cal_steps, "base": base_ck["config"]["name"]},
            "state": {k: v.cpu() for k, v in cal.state_dict().items()},
            "training": [(int(r["tx_id"]), r["view"]) for r in rows],
            "ref": base_ck["ref"],
            "parent": parent_sha,
        },
        cal_dest,
    )

    # 4b. P26_set_2 Correlated('hybrid') for balanced projection
    pnet = Correlated("hybrid").to(device)
    model.path_calibration = cal
    gf = []
    with torch.no_grad():
        for r in rows[: min(64, len(rows))]:
            s = _load_sample(data_dir, r)
            panel = Panel(4, 4, "tr38901", float(s["yaw"]))
            rx_node = model.receiver(s["xyz"], float(s["angle"]))
            h_cal, ld_c, q_c, _, _ = model.illuminate(s["tx"], panel)._propagate(rx_node, stage="calibrated")
            gi, _ = describe(q_c[None], h_cal[:1], ld_c[None])
            gf.append(gi)
    pnet.init_stats(torch.cat(gf, 0))
    pnet.train()
    opt_p = torch.optim.AdamW(pnet.parameters(), lr=1.15e-4, weight_decay=0.02)
    t1 = time.monotonic()
    feature_mode = getattr(pnet, "features_mode", pnet.mode)
    for step in range(1, panel_steps + 1):
        r = rows[int(rng.integers(len(rows)))]
        s = _load_sample(data_dir, r)
        panel = Panel(4, 4, "tr38901", float(s["yaw"]))
        rx_node = model.receiver(s["xyz"], float(s["angle"]))
        with torch.no_grad():
            h_cal, ld_c, q_c, a_leg, b_leg = model.illuminate(s["tx"], panel)._propagate(rx_node, stage="calibrated")
            g_i, _ = describe(q_c[None], h_cal[:1], ld_c[None])
            feat_i = features_at_link(feature_mode, model.scene, a_leg, b_leg, q_c, h_cal, ld_c)
        target, reg = pnet(g_i, feat_i, h_cal[:1], ld_c[None])
        # Probe synthesis with w = s["probe"] against db1 ground truth.
        w = torch.as_tensor(s["probe"], device=device, dtype=torch.complex64)
        # Apply linear isotropic projection on target, scaled to keep exact Gram preservation across w.
        h_proj, _ = iso_operator(torch.cat([h_cal[:1], ((h_cal[1:] * w[:, None, None]).sum(0, keepdim=True))]), target, "coherent")
        h_probe = h_proj[1]
        h_gt = _sparse_to_channel(s["x"], s["idx"], torch.device(device))
        stride = int(s["stride"]) if "stride" in s else 3
        db_gt = torch.as_tensor(s["db1"], device=device, dtype=torch.float32) if "db1" in s else None
        loss = _spectral_loss(h_probe, h_gt, reg[0], _cbf_matrix(stride, device), _mvdr_matrix(stride, device), db_gt, model.scale)
        opt_p.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pnet.parameters(), 2.0, error_if_nonfinite=True)
        opt_p.step()
        if step == 1 or step % 100 == 0 or step == panel_steps:
            print(f"[Stage 4b/P26_set_2] step {step}/{panel_steps} loss={float(loss):.4f} ({time.monotonic()-t1:.1f}s)", flush=True)

    _save_atomic(
        {
            "config": {
                "projection": "coherent", "base": base_ck["config"]["name"], "mode": "hybrid",
                "stride": 6, "batch": 1, "seed": seed, "lr": 1.15e-4, "prefix": "P26",
                "steps": panel_steps, "name": "P26_set_2", "objective": "set", "route": "path",
            },
            "state": {k: v.cpu() for k, v in pnet.state_dict().items()},
            "training": [(int(r["tx_id"]), r["view"]) for r in rows],
            "ref": base_ck["ref"],
            "parent": parent_sha,
        },
        panel_dest,
    )
    return cal_dest, panel_dest


def run_pipeline(
    geometry: Path,
    data_dir: Path,
    output: Path,
    *,
    stages: tuple[str, ...] = ("support", "base", "iso_filter", "iso_energy", "panel"),
    max_steps: int | None = None,
    limit: int | None = None,
    device: str = "cpu",
) -> dict[str, str]:
    """Run all requested H-RFGS training stages end-to-end from physical Gaussians."""
    output.mkdir(parents=True, exist_ok=True)
    field_dir = data_dir / "field_v1" if (data_dir / "field_v1").is_dir() else data_dir
    geom_path = output / "lobby.field.npz" if "support" in stages or not str(geometry).endswith(".field.npz") else geometry

    artifacts: dict[str, str] = {}
    if "support" in stages and not str(geometry).endswith(".field.npz"):
        if geom_path.exists():
            geom_path.unlink()
        n_planes, n_surfels = build_support(geometry, geom_path)
        print(f"[Stage 0/support] Built {geom_path}: {n_planes} planes, {n_surfels} surface elements.", flush=True)
        artifacts["geometry"] = str(geom_path)
    else:
        geom_path = geometry
        artifacts["geometry"] = str(geom_path)

    base_ckpt = output / "WT8_point.pt"
    filter_ckpt = output / "V20_plain_12000.pt"
    if "base" in stages:
        base_ckpt = train_base(
            geom_path, field_dir, output, steps=max_steps or 8000, limit=limit, device=device
        )
        artifacts["WT8_point"] = str(base_ckpt)
    if "iso_filter" in stages:
        filter_ckpt = train_iso_filter(
            geom_path, base_ckpt, field_dir, output, steps=max_steps or 12000, limit=limit, device=device
        )
        artifacts["V20_plain_12000"] = str(filter_ckpt)
    if "iso_energy" in stages:
        energy_ckpt = train_iso_energy(
            geom_path, base_ckpt, filter_ckpt, field_dir, output, steps=max_steps or 4000, limit=limit, device=device
        )
        artifacts["V22_energy"] = str(energy_ckpt)
    if "panel" in stages:
        cal_ckpt, panel_ckpt = train_panel(
            geom_path,
            base_ckpt,
            field_dir,
            output,
            cal_steps=max_steps or 1800,
            panel_steps=max_steps or 1536,
            limit=limit,
            device=device,
        )
        artifacts["P19_joint"] = str(cal_ckpt)
        artifacts["P26_set_2"] = str(panel_ckpt)
    (output / "training_manifest.json").write_text(json.dumps(artifacts, indent=2) + "\n", encoding="utf-8")
    return artifacts
