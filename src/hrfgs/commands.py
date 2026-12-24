"""Conditional response of the frozen 4x4 panel, evaluated on the crossed split.

Only one factor changes in a pair. For each of eight settings we compare the
matching prediction with (i) the same beam at the other yaw and (ii) each of
the other three beams at the same yaw. Also score a privileged old reference.
No refitting or signal from a target reference is used to construct a prediction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from . import Panel, SpectrumRenderer
from .compare import save_compare_row
from .mobility import make_rgb, plain, read_rows
from .optical import OpticalRenderer
from .validation import build_model


def reference(z, renderer, j, k):
    coherent = torch.tensor(z["coherent" + str(j)][k], dtype=torch.complex64)
    v = (coherent.conj() @ renderer.cbf).abs().view(200, 300)
    u = ((v - v.min()) / (v.max() - v.min()).clamp_min(1e-12)).numpy()
    return plain(u, z["pd" + str(j)][k], z["db" + str(j)][k])


def images_to_scores(predicted, truth):
    """Rows index the target, columns the reused setting."""
    out = {}
    for name in ("cb_rgb", "mv_rgb"):
        def matrix(a, b):
            # Compute a pairwise squared-distance matrix without rounding
            # nearly identical high-SNR maps to zero.
            x = np.stack([v[name].reshape(-1) for v in a]).astype(np.float64)
            y = np.stack([v[name].reshape(-1) for v in b]).astype(np.float64)
            e = ((x * x).sum(1)[:, None] + (y * y).sum(1)[None] - 2 * x @ y.T)
            return -10 * np.log10(np.maximum(e / (x.shape[1] * 255**2), 1.e-15))
        out[name] = matrix(truth, predicted)
        out["ref_" + name] = matrix(truth, truth)
    for name, key in [("mv", "db"), ("cb", "cb")]:
        x = np.stack([v[key].reshape(-1) for v in predicted]).astype(np.float64)
        y = np.stack([v[key].reshape(-1) for v in truth]).astype(np.float64)
        for suffix, data in [("_error", x - y), ("_truth", y)]:
            g = data @ data.T / data.shape[1]
            out[name + suffix] = np.diag(g)[:, None] + np.diag(g)[None] - 2 * g
    return out


def pair_rows(txid, view, keys, predicted, truth):
    scores = images_to_scores(predicted, truth)
    for t, (yaw, beam) in enumerate(keys):
        a = predicted[t]["power"]
        b = truth[t]["power"]
        target = dict(
            tx=txid, view=view, yaw=yaw, beam=beam,
            cb_rgb=scores["cb_rgb"][t, t], mv_rgb=scores["mv_rgb"][t, t],
            abs_db=abs(10 * np.log10(a.sum() / b.sum())),
            w1_ns=.5 * np.abs((a / a.sum() - b / b.sum()).cumsum()).sum(),
        )
        for s, (old_yaw, old_beam) in enumerate(keys):
            if int(old_yaw != yaw) + int(old_beam != beam) != 1:
                continue
            row = dict(target, change="yaw" if yaw != old_yaw else "beam",
                       old_yaw=old_yaw, old_beam=old_beam)
            for name, score in scores.items():
                name_out = "old_" + name if name in ("cb_rgb", "mv_rgb") else name
                row[name_out] = score[t, s]
            yield row


def sample(root, rec):
    with ZipFile(root / rec["archive"]) as archive:
        raw = archive.read(rec["member"])
    if hashlib.sha256(raw).hexdigest() != rec["sha256"]:
        raise ValueError("Damaged beam archive member")
    return np.load(io.BytesIO(raw), allow_pickle=False)


@torch.no_grad()
def run(root, output, start, stop, save_images=False):
    if not (0 <= start < stop <= 512):
        raise ValueError("Select a nonempty range within [0,512)")
    tick = time.monotonic()
    model = build_model(root, "panel")
    renderer = SpectrumRenderer()
    opt_renderer = OpticalRenderer.from_data_dir(root) if save_images else None
    records = [r for r in read_rows(root / "index/beam.csv") if r["split"] == "sealed"]
    records.sort(key=lambda r: (int(r["tx_id"]), int(r["view"])))
    assert len(records) == len({(r["tx_id"], r["view"]) for r in records}) == 512
    output.mkdir(parents=True, exist_ok=True)
    cache = {}
    for left in range(start, stop, 16):
        right = min(left + 16, stop)
        destination = output / f"pairs_{left:04d}_{right:04d}.csv"
        if destination.exists():
            if len(read_rows(destination)) != 32 * (right - left):
                raise RuntimeError(f"Unexpected row count {destination}")
            print("Keeping", destination, flush=True)
            continue
        rows = []
        for rec in records[left:right]:
            txid, view = int(rec["tx_id"]), int(rec["view"])
            with sample(root, rec) as z:
                # Until predicted responses are fixed, read only requested
                # endpoint settings, panel orientation and commanded weights.
                tx, rx = z["tx"], z["rx"]
                rx_yaw, beams, names = float(z["rx_yaw"]), z["probes"], z["names"]
                assert np.isclose(float(z["yaw2"] - z["yaw1"]), np.pi / 3)
                assert len(beams) == len(set(names)) == 4
                receiver = model.receiver(rx, rx_yaw)
                estimated, keys = [], []
                for j in (1, 2):
                    yaw = float(z["yaw" + str(j)])
                    key = (txid, tuple(tx), yaw)
                    if key not in cache:
                        if len(cache) >= 2:
                            cache.clear()
                        cache[key] = model.illuminate(tx, Panel(4, 4, "tr38901", yaw))
                    link = receiver.query(cache[key])
                    lo, hi = link.reference_db
                    for k, name in enumerate(names):
                        w = torch.as_tensor(beams[k], dtype=torch.complex64)
                        estimated.append(make_rgb(prediction_with_weight(renderer, link, w), renderer, lo, hi))
                        keys.append(((j - 1) * 60, str(name)))
                truth = [make_rgb(reference(z, renderer, j, k), renderer, lo, hi)
                         for j in (1, 2) for k in range(4)]
                if save_images:
                    opt_rgb = opt_renderer.render(rx, rx_yaw) if opt_renderer is not None else None
                    for idx, (pred_map, gt_map) in enumerate(zip(estimated, truth)):
                        j_yaw, b_idx = 1 + idx // 4, idx % 4
                        stem = f"{txid}_{view}_yaw{j_yaw}_b{b_idx}.png"
                        for op, mk in (("CBF", "cb_rgb"), ("MVDR", "mv_rgb")):
                            (output / op / "renders").mkdir(parents=True, exist_ok=True)
                            (output / op / "gt").mkdir(parents=True, exist_ok=True)
                            Image.fromarray(pred_map[mk]).save(output / op / "renders" / stem)
                            Image.fromarray(gt_map[mk]).save(output / op / "gt" / stem)
                        save_compare_row(
                            output / "compare" / stem,
                            view_id=f"{txid}_{view}_yaw{j_yaw}_b{b_idx}",
                            cb_gt=gt_map["cb_rgb"],
                            cb_pred=pred_map["cb_rgb"],
                            mv_gt=gt_map["mv_rgb"],
                            mv_pred=pred_map["mv_rgb"],
                            optical=opt_rgb,
                            subtitle=f"{(j_yaw - 1) * 60}° {names[b_idx]}",
                        )
                    (output / "weights").mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        output / "weights" / f"{txid}_{view}.npz",
                        probes=beams,
                        names=np.asarray([str(n) for n in names]),
                        yaws=np.asarray([float(z["yaw1"]), float(z["yaw2"])]),
                        q1=z["q1"],
                        q2=z["q2"],
                    )
                rows.extend(pair_rows(txid, view, keys, estimated, truth))
        assert len(rows) == (right - left) * 32
        temp = destination.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(destination)
        print(f"Finished [{left},{right}) in {time.monotonic()-tick:.1f} s total", flush=True)


def prediction_with_weight(renderer, link, weights):
    y = renderer.render(link, weights)
    return plain(y["cbf"].numpy(), y["delay_power"].numpy(), y["mvdr_db"].numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=512)
    parser.add_argument("--save-images", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.data, args.output, args.start, args.stop, save_images=args.save_images)
