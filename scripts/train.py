"""Train H-RFGS checkpoints directly from frozen physical 3D Gaussians and optionally evaluate."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrfgs.training import run_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--geometry",
        type=Path,
        default=None,
        help="Path to raw physical Gaussians (point_cloud.ply / chkpnt30000.pth) or *.field.npz",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing field_v1/ and physical_gaussians/")
    parser.add_argument("--output", type=Path, default=Path("outputs/retrain"))
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=["support", "base", "iso_filter", "iso_energy", "panel", "all"],
        default=["all"],
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on steps per stage (useful for smoke/fast runs)")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on training links loaded per stage")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--evaluate-after", action="store_true", help="Verify loading retrained iso & panel FieldModels")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    geom = args.geometry
    if geom is None:
        ply = args.data_dir / "physical_gaussians" / "point_cloud.ply"
        npz = args.data_dir / "field_v1" / "models" / "lobby.field.npz"
        geom = ply if ply.is_file() else npz
    if not geom.is_file():
        raise FileNotFoundError(f"Physical geometry file not found: {geom}")

    stages = ("support", "base", "iso_filter", "iso_energy", "panel") if "all" in args.stages else tuple(args.stages)
    artifacts = run_pipeline(
        geom,
        args.data_dir,
        args.output,
        stages=stages,
        max_steps=args.max_steps,
        limit=args.limit,
        device=args.device,
    )
    if args.evaluate_after:
        from hrfgs import FieldModel, Panel, SpectrumRenderer

        gpath = Path(artifacts["geometry"])
        r = SpectrumRenderer(args.device)
        if (args.output / "V22_energy.pt").is_file():
            iso = FieldModel(gpath, args.output / "WT8_point.pt", args.output / "V20_plain_12000.pt", energy=args.output / "V22_energy.pt", device=args.device)
            scan = r.render(iso.illuminate([4.0, 0.0, 0.3]).query([0.0, 0.0, 0.0], 0.0))
            print("Verified retrained iso forward pass:", tuple(scan["mvdr_rgb"].shape))
        if (args.output / "P26_set_2.pt").is_file():
            panel = FieldModel(
                gpath, args.output / "WT8_point.pt", args.output / "P26_set_2.pt",
                projection="balanced", calibration=args.output / "P19_joint.pt", device=args.device,
            )
            link = panel.illuminate([4.0, 0.0, 0.3], Panel(4, 4, "tr38901", 0.0)).query([0.0, 0.0, 0.0], 0.0)
            w = link.optimal()
            scan = r.render(link, w)
            print("Verified retrained panel + optimal beam forward pass:", tuple(scan["mvdr_rgb"].shape), "beam norm:", float(w.norm()))


if __name__ == "__main__":
    main()
