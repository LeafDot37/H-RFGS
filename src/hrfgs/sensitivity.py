"""Check both LPIPS input conventions on paired, fully available public images.

No weights are fitted. Run after benchmark.py with the released RF-3DGS
renderings and original images provided by their owner. Only metrics are saved.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .benchmark import test_views, rgb
from .perceptual import VGGScore


def load_image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def stats(rows, key):
    pairs = np.array([[r["rf_" + key], r["field_" + key]] for r in rows])
    indices = np.array([(int(r["view"]) - 1) // 4 for r in rows])
    _, group = np.unique(indices, return_inverse=True)
    n = int(group.max()) + 1
    rng = np.random.default_rng(191226)
    # Same paired observations, sampled by physical site even if a view is absent.
    choices = rng.integers(0, n, size=(5000, n))
    d = pairs[:, 1] - pairs[:, 0]
    sums, sizes = np.bincount(group, weights=d), np.bincount(group)
    draws = sums[choices].sum(1) / sizes[choices].sum(1)
    return dict(
        reference=pairs[:, 0].mean().item(),
        field=pairs[:, 1].mean().item(),
        delta=d.mean().item(),
        lower=int((d < 0).sum()),
        interval=np.percentile(draws, [2.5, 97.5]).tolist(),
        positions=n,
    )


@torch.inference_mode()
def evaluate(root, replay, output, device="cpu"):
    out = Path(output)
    out.mkdir(exist_ok=True, parents=True)
    spectra = Path(root) / "training-rf-spectrum"
    test_views(spectra)
    summary = {}
    net = VGGScore().to(device)
    for mode in ("CBF", "MVDR"):
        name = "3dgs_" + mode + "_100"
        pub = Path(root) / "RF-3DGS_trained_RRF" / name
        prior = json.loads((pub / "per_view.json").read_text())["ours_40000"]
        gt = spectra / name
        ids = (gt / "test_index.txt").read_text().split()
        records = []
        skipped = []
        for index, v in enumerate(ids):
            k = f"{index:05d}.png"
            a = pub / "test" / "ours_40000"
            if not all((a / d / k).is_file() for d in ("gt", "renders")):
                skipped.append(v)
                continue
            target = load_image(gt / "images" / (v + ".png"))
            if not np.array_equal(load_image(a / "gt" / k), target):
                raise ValueError(f"Inconsistent reference at {mode} {v}")
            ref = rgb(load_image(a / "renders" / k), device)
            y = rgb(target, device)
            x = rgb(load_image(Path(replay) / mode / (v + ".png")), device)
            p = torch.cat([ref, x])
            score = net(torch.cat([p, 2 * p - 1]), torch.cat([y, y, 2 * y - 1, 2 * y - 1]))
            base, ours, b2, o2 = score.flatten().tolist()
            records.append(dict(view=v, rf_historical=base, field_historical=ours,
                                rf_standard=b2, field_standard=o2,
                                abs_rf_diff=abs(base - prior["LPIPS"][k])))
            if len(records) % 80 == 0:
                print(mode, len(records), flush=True)
        if not records:
            raise ValueError(f"No complete {mode} comparisons")
        with (out / (mode + ".csv")).open("w", encoding="utf-8", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=records[0])
            w.writeheader()
            w.writerows(records)
        summary[mode] = dict(
            n=len(records), omitted=skipped,
            max_abs_rf_diff=max(x["abs_rf_diff"] for x in records),
            historical=stats(records, "historical"),
            standard=stats(records, "standard"),
        )
        print(mode, summary[mode], flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    evaluate(args.reference, args.replay, args.output, args.device)


if __name__ == "__main__":
    main()
