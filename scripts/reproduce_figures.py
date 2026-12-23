"""Regenerate paper figures from ModelScope figure_inputs and/or fresh evaluation outputs."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_SCRIPTS = Path(__file__).resolve().parent / "figures"

ALL_FIGURES = [
    "application",
    "architecture",
    "invariants",
    "spectra",
    "paired",
    "transmitters",
    "excitation",
    "refresh",
    "decisions",
    "quantiles",
    "commands",
    "weights",
    "outcomes",
    "beams",
    "spatial",
    "proximity",
    "room_transfer",
]


def overlay_fresh_eval(work_data: Path, eval_dir: Path) -> None:
    """Update figure CSV inputs from fresh evaluation outputs when complete splits exist."""
    frozen_csv = eval_dir / "frozen" / "per_link.csv"
    if frozen_csv.is_file():
        df = pd.read_csv(frozen_csv)
        iso = df[df.method == "V22_energy"].set_index(["tx", "view"]).sort_index()
        panel = df[df.method == "P26_set_2"].set_index(["tx", "view"]).sort_index()
        if len(iso) == 768 and len(panel) == 768:
            joined = iso.join(panel, lsuffix="_iso", rsuffix="_panel").reset_index()
            if (work_data / "heldout.csv").is_file():
                base_h = pd.read_csv(work_data / "heldout.csv").set_index(["tx", "view"])
                fresh_h = joined.set_index(["tx", "view"])
                for col in fresh_h.columns:
                    if col in base_h.columns:
                        base_h[col] = fresh_h[col].reindex(base_h.index).fillna(base_h[col])
                base_h.reset_index().to_csv(work_data / "heldout.csv", index=False)
            else:
                joined.to_csv(work_data / "heldout.csv", index=False)
            panel_reset = panel.reset_index()
            cols = ["tx", "view", "w", "two", "dft16", "dft_pred", "bits", "phase", "los", "capture", "mv_rgb", "mv_deg"]
            avail = [c for c in cols if c in panel_reset.columns]
            panel_reset[avail].to_csv(work_data / "power.csv", index=False)
            print("Updated heldout.csv and power.csv from fresh frozen evaluation.")

    routes = sorted((eval_dir / "mobility").glob("route_*.csv")) if (eval_dir / "mobility").is_dir() else []
    if len(routes) == 10:
        rows = []
        for p in routes:
            rdf = pd.read_csv(p)
            for (route_id, view), grp in rdf.groupby(["route", "view"]):
                pick = int(grp.iloc[0]["pick"])
                stay_gain = float(grp["gt_db"].max() - grp.loc[grp.k == 0, "gt_db"].iloc[0])
                pred_gain = float(grp.loc[grp.k == pick, "gt_db"].iloc[0] - grp.loc[grp.k == 0, "gt_db"].iloc[0])
                loss_val = float(grp["gt_db"].max() - grp.loc[grp.k == pick, "gt_db"].iloc[0])
                rows.append({
                    "method": "V22_energy",
                    "tx": int(route_id),
                    "view": int(view),
                    "loss": loss_val,
                    "gain": pred_gain,
                    "worse": int(pred_gain < -1.0),
                    "within": int(loss_val <= 1.0),
                    "pick": pick,
                    "top": int(loss_val < 1e-6),
                    "stay": stay_gain,
                })
        if rows:
            pd.DataFrame(rows).to_csv(work_data / "position_decisions.csv", index=False)
            print("Updated position_decisions.csv from fresh mobility evaluation.")

    cmd_files = sorted((eval_dir / "commands").glob("pairs_*.csv")) if (eval_dir / "commands").is_dir() else []
    if cmd_files:
        cdf = pd.concat([pd.read_csv(p) for p in cmd_files], ignore_index=True)
        if len(cdf) == 16384 and (work_data / "crossed.csv").is_file():
            unique_cmd = cdf.drop_duplicates(subset=["tx", "view", "yaw", "beam"]).set_index(["tx", "view", "yaw", "beam"])
            base_cmd = pd.read_csv(work_data / "crossed.csv").set_index(["tx", "view", "yaw", "beam"])
            for col in ("cb_rgb", "mv_rgb", "abs_db", "w1_ns"):
                if col in unique_cmd.columns and col in base_cmd.columns:
                    base_cmd[col] = unique_cmd[col].reindex(base_cmd.index).fillna(base_cmd[col])
            base_cmd.reset_index().to_csv(work_data / "crossed.csv", index=False)
            print("Updated crossed.csv metrics from fresh commands evaluation.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing figure_inputs/ (downloaded from ModelScope)",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=None,
        help="Optional directory produced by evaluate_all.py to inject fresh metrics",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--figures", nargs="+", default=ALL_FIGURES)
    args = parser.parse_args()

    src_data = args.data_dir / "figure_inputs" if (args.data_dir / "figure_inputs").is_dir() else args.data_dir
    if not (src_data / "panels.npz").is_file():
        raise FileNotFoundError(
            f"Missing {src_data / 'panels.npz'}. Run: python scripts/download_data.py --subset quick --output {args.data_dir}"
        )

    work_data = args.output / "_work_inputs"
    if work_data.exists():
        shutil.rmtree(work_data)
    shutil.copytree(src_data, work_data)
    if args.eval_dir is not None:
        overlay_fresh_eval(work_data, args.eval_dir)

    args.output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["HRFGS_FIGURE_DATA"] = str(work_data.resolve())
    env["HRFGS_FIGURE_OUT"] = str(args.output.resolve())

    for name in args.figures:
        script = FIG_SCRIPTS / f"{name}.py"
        if not script.is_file():
            raise FileNotFoundError(f"Unknown figure script: {script}")
        subprocess.run([sys.executable, str(script)], cwd=FIG_SCRIPTS, env=env, check=True)
        print(f"Generated {name} -> {args.output / (name + '.png')}")


if __name__ == "__main__":
    main()
