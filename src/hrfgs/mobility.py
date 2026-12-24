"""Paired transmitter displacement with frozen weights and no fitting.

Compute predictions at all four possible positions before reading the simulator
outputs. For every move, compare a fresh prediction with the initial prediction
and with a reference at the origin (requires information unavailable to both).
"""

import argparse
import csv
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from . import SpectrumRenderer
from .compare import save_compare_row
from .optical import OpticalRenderer
from .validation import build_model


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plain(image, power, db):
    return {
        "cb": image,
        "power": np.asarray(power, dtype=np.float64),
        "db": np.asarray(db, dtype=np.float64),
    }


def truth(root, row, tx, rx, angle, k, route):
    with ZipFile(root / row["archive"]) as archive:
        raw = archive.read(row["member"])
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Damaged shift label")
    with np.load(io.BytesIO(raw), allow_pickle=False) as s:
        np.testing.assert_allclose(tx, s["tx"], rtol=0, atol=1.e-6)
        np.testing.assert_allclose(rx, s["xyz"], rtol=0, atol=1.e-6)
        if not (abs(angle - float(s["angle"])) < 1.e-6 and int(s["k"]) == k
                and int(s["route"]) == route and int(s["view"]) == int(row["view"])):
            raise ValueError("Pose, route or view mismatch")
        return plain(s["cb"].astype(np.float32) / 65535, s["pd"], s["db"])


def make_rgb(s, render, lo, hi):
    s["cb_rgb"] = render.rgb(torch.as_tensor(s["cb"], dtype=torch.float32)).numpy()
    u = ((torch.as_tensor(s["db"], dtype=torch.float32) - lo) / (hi - lo)).clamp(0, 1)
    s["mv_rgb"] = render.rgb(u).numpy()
    return s


def psnr(x, y):
    error = np.mean(((x.astype(np.float64) - y) / 255.0) ** 2)
    return -10 * np.log10(max(1.e-15, error))


def compare(p, y):
    a, b = p["power"], y["power"]
    w1 = 0.5 * np.abs(np.cumsum(a / a.sum() - b / b.sum())).sum()
    return {
        "cb_rgb": psnr(p["cb_rgb"], y["cb_rgb"]),
        "mv_rgb": psnr(p["mv_rgb"], y["mv_rgb"]),
        "w1_ns": w1,
        "abs_db": abs(10 * np.log10(a.sum() / b.sum())),
    }


def prediction(render, link):
    y = render.render(link)
    return plain(y["cbf"].numpy(), y["delay_power"].numpy(), y["mvdr_db"].numpy())


@torch.no_grad()
def evaluate(root, output, routes, save_images=False):
    tick = time.monotonic()
    model = build_model(root, "iso")
    render = SpectrumRenderer()
    opt_renderer = OpticalRenderer.from_data_dir(root) if save_images else None
    index = root / "index"
    plan = json.loads((index / "local_plan23.json").read_text(encoding="utf-8"))
    rx_info = {int(r["view"]): r for r in read_rows(index / "receivers.csv")}
    labels = {(int(r["tx_id"]), int(r["view"])): r
              for r in read_rows(index / "shift.csv") if r["split"] == "local_test"}
    output.mkdir(parents=True, exist_ok=True)
    for route in plan["rows"]:
        i = int(route["route"])
        if route["group"] != "local_test" or i not in routes:
            continue
        dest = output / f"route_{i:02d}.csv"
        if dest.exists():
            if len(read_rows(dest)) != 128:
                raise RuntimeError(f"Unexpected row count in {dest}")
            print("Keeping", dest, flush=True)
            continue
        ids, tx = route["ids"], np.array(route["xyz"])
        np.testing.assert_allclose(np.linalg.norm(tx - tx[0], axis=1), route["lengths"], atol=1.e-6)
        fields = [model.illuminate(t) for t in tx]
        records = []
        for view in map(int, route["views"]):
            r = rx_info[view]
            rx = np.array([float(r[x]) for x in ["rx_x", "rx_y", "rx_z"]])
            angle = float(r["rx_yaw_rad"])
            receiver = model.receiver(rx, angle)
            links = [receiver.query(field) for field in fields]
            lo, hi = links[0].reference_db
            estimates = [make_rgb(prediction(render, link), render, lo, hi) for link in links]
            pick = int(np.argmax([x["power"].sum() for x in estimates]))
            refs = [make_rgb(truth(root, labels[n, view], tx[k], rx, angle, k, i), render, lo, hi)
                    for k, n in enumerate(ids)]
            opt_rgb = opt_renderer.render(rx, angle) if (save_images and opt_renderer is not None) else None
            for k, (p, y) in enumerate(zip(estimates, refs)):
                if save_images:
                    stem = f"route{i:02d}_{view}_k{k}.png"
                    for op, mk in (("CBF", "cb_rgb"), ("MVDR", "mv_rgb")):
                        (output / op / "renders").mkdir(parents=True, exist_ok=True)
                        (output / op / "gt").mkdir(parents=True, exist_ok=True)
                        Image.fromarray(p[mk]).save(output / op / "renders" / stem)
                        Image.fromarray(y[mk]).save(output / op / "gt" / stem)
                    save_compare_row(
                        output / "compare" / stem,
                        view_id=f"route{i:02d}_{view}_k{k}",
                        cb_gt=y["cb_rgb"],
                        cb_pred=p["cb_rgb"],
                        mv_gt=y["mv_rgb"],
                        mv_pred=p["mv_rgb"],
                        optical=opt_rgb,
                    )
                rec = dict(route=i, view=view, k=k, tx=ids[k], distance=route["lengths"][k],
                           pred_db=10 * np.log10(p["power"].sum()),
                           gt_db=10 * np.log10(y["power"].sum()), pick=pick)
                for tag, q in [("new", p), ("old", estimates[0]), ("reference", refs[0])]:
                    if tag == "reference" and k == 0:
                        continue  # comparing a label with itself is undefined in dB
                    rec.update({tag + "_" + m: val for m, val in compare(q, y).items()})
                for op, key in [("mv", "db"), ("cb", "cb")]:
                    a = y[key].astype(np.float64) - refs[0][key]
                    b = p[key].astype(np.float64) - estimates[0][key]
                    rec[op + "_change"] = np.mean((a - b) ** 2)
                    rec[op + "_true"] = np.mean(a ** 2)
                records.append(rec)
        assert len(records) == 128
        tmp = dest.with_suffix(".partial")
        with tmp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[1]))
            writer.writeheader()
            writer.writerows(records)
        tmp.replace(dest)
        print(f"Route {i}: {len(records)} cases. Elapsed {time.monotonic()-tick:.1f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--routes", nargs="+", type=int, choices=range(10), default=list(range(10)))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--save-images", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    evaluate(a.data, a.output, a.routes, save_images=a.save_images)


if __name__ == "__main__":
    main()
