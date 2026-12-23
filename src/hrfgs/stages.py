"""Post-hoc mechanism check on identical panel queries. Never changes the weights.

See the project README for the order of operations. The readout control keeps
the final gain and beam-dependent loading but skips the delay residual update.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np
import torch

from . import Panel
from . import validation as v


def compare(a, b, y):
    """Relative error after undoing one known positive gain."""
    base = a.gram()
    q = (b.gram() / y.double().square() - base).norm() / base.norm()
    s = a.basis.cdouble().sum(-1)
    delta = b.basis.cdouble().sum(-1) / y.double() - s
    return float(q), float(delta.norm() / s.norm())


def stages(field, receiver):
    trace = {}
    full = field._propagate(receiver, trace=trace)
    controls = {
        name: replace(full, basis=trace[name], loading=trace["base_loading"], loading_q=None)
        for name in ("raw", "proposal", "calibrated")
    }
    controls["readout"] = replace(full, basis=trace["calibrated"] * full.gain)
    controls["projected"] = full
    return controls


def active_set(data):
    queries = json.loads((data / "index/frozen_queries.json").read_text(encoding="utf8"))
    with (data / "index/axes.csv").open(encoding="utf8", newline="") as f:
        rows = {(int(r["tx_id"]), r["view"]): r for r in csv.DictReader(f) if r["split"] == "frozen"}
    if len(queries) != 768 or len(rows) != 768 or set(rows) != {(q["id"], q["v"]) for q in queries}:
        raise ValueError("Unexpected held-out split")
    return queries, rows


@torch.inference_mode()
def evaluate(a):
    v.D = a.device
    torch.set_num_threads(a.threads)
    if not 0 <= a.start < a.stop <= 768:
        raise ValueError("Use 0 <= start < stop <= 768")
    a.output.mkdir(parents=True, exist_ok=True)
    queries, records = active_set(a.data)
    field_model = v.build_model(a.data, "panel", a.device)
    score = v.Metrics()
    dest = a.output / f"controls_{a.start:04}_{a.stop:04}.csv"
    if dest.exists():
        raise FileExistsError(dest)
    previous = None
    start = time.monotonic()
    with dest.with_suffix(".tmp").open("w", encoding="utf8", newline="") as stream:
        writer = None
        for index in range(a.start, a.stop):
            r = queries[index]
            tx, view = r["id"], r["v"]
            key = (tx, tuple(r["xyz"]), r["yaw"])
            if key != previous:
                field = field_model.illuminate(r["xyz"], Panel(4, 4, "tr38901", r["yaw"]))
                previous = key
            rx = field_model.receiver(np.asarray(r["rx_m"], dtype=np.float32), r["rx_yaw_rad"])
            controls = stages(field, rx)
            seed = 6418 + 10000 * tx + int(view)
            command = v.pilot(seed)
            images = {k: score.renderer.render(link, command) for k, link in controls.items()}
            decisions = {k: link.probes(2) for k, link in controls.items()}
            cal = controls["calibrated"]
            qerr, serr = compare(cal, controls["projected"], controls["projected"].gain)
            cbmax = float((images["calibrated"]["cbf"] - images["projected"]["cbf"]).abs().max())
            with v.load_record(a.data, records[tx, view]) as z:
                if str(z["group"]) != "frozen" or int(z["seed"]) != seed or int(z["stride"]) != 1:
                    raise ValueError("Incorrect reference")
                if not np.allclose(z["tx"], r["xyz"]) or not np.allclose(z["xyz"], r["rx_m"]):
                    raise ValueError("Position mismatch")
                tensor = lambda k: torch.as_tensor(z[k], device=a.device)
                if not torch.allclose(tensor("probe"), command, atol=1e-7, rtol=1e-6):
                    raise ValueError("Command mismatch")
                truth = tensor("q1").cdouble()
                cb = tensor("cb1").float() / 65535.
                db = tensor("db1")
                profile = tensor("pd1")
                for name, link in controls.items():
                    scores = score.compare(images[name], cb, db, profile, link.reference_db, 1)
                    beams = dict(w=decisions[name][0], runner=decisions[name][1])
                    scores.update(v.beam_stats(truth, beams, link))
                    row = dict(tx=tx, view=view, method=name, q_invariance=qerr,
                               coherent_invariance=serr, cbf_max_change=cbmax, **scores)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
            stream.flush()
            if index == a.start or (index+1) % 32 == 0:
                print(index+1, "links through index", index, "seconds", round(time.monotonic()-start, 2), flush=True)
    dest.with_suffix(".tmp").replace(dest)
    print("Wrote", dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--start", type=int, default=0, help="First query, zero-based")
    p.add_argument("--stop", type=int, default=768, help="Exclusive stop")
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
