"""Run end-to-end H-RFGS verification and paper benchmark evaluations."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrfgs import demo  # noqa: E402
from hrfgs.validation import evaluate as eval_frozen  # noqa: E402
from hrfgs.commands import run as eval_commands  # noqa: E402
from hrfgs.mobility import evaluate as eval_mobility  # noqa: E402
from hrfgs.benchmark import run as eval_public  # noqa: E402


TASK_FIGURES = {
    "public": ["spectra"],
    "frozen": ["paired", "transmitters", "decisions", "quantiles", "beams", "spatial", "proximity"],
    "commands": ["excitation", "commands", "weights"],
    "mobility": ["decisions", "outcomes"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Root directory containing field_v1/ (from download_data.py)",
    )
    parser.add_argument(
        "--rf3dgs-dir",
        type=Path,
        default=None,
        help="Optional RF-3DGS dataset root (defaults to examples/rf3dgs_public when present)",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/eval"))
    parser.add_argument(
        "--split",
        nargs="+",
        choices=["demo", "frozen", "commands", "mobility", "public", "all"],
        default=["demo"],
    )
    parser.add_argument("--limit", type=int, default=768, help="Max links for frozen split (default 768)")
    parser.add_argument("--public-limit", type=int, default=640, help="Max views for public split (default 640)")
    parser.add_argument("--routes", nargs="+", type=int, default=list(range(10)), help="Mobility routes (0..9)")
    parser.add_argument("--command-stop", type=int, default=512, help="Upper bound in [1, 512] for commands split")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lpips", action="store_true")
    parser.add_argument("--skip-images", action="store_true", help="Skip saving per-link gt/renders/compare PNGs and beam weights")
    args = parser.parse_args()

    save_images = not args.skip_images
    rf3dgs_dir = args.rf3dgs_dir
    if rf3dgs_dir is None and (ROOT / "examples" / "rf3dgs_public" / "CBF" / "gt").is_dir():
        rf3dgs_dir = ROOT / "examples" / "rf3dgs_public"

    splits = set(args.split)
    if "all" in splits:
        splits = {"demo", "frozen", "commands", "mobility"}
        if rf3dgs_dir is not None:
            splits.add("public")

    args.output.mkdir(parents=True, exist_ok=True)
    field_dir = args.data_dir / "field_v1" if (args.data_dir / "field_v1").is_dir() else args.data_dir
    results = {}

    if "demo" in splits:
        demo_dir = args.output / "demo"
        if demo_dir.exists():
            results["demo"] = json.loads((demo_dir / "report.json").read_text(encoding="utf-8"))
        else:
            results["demo"] = demo.run(demo_dir, steps=8)
        print("E2E synthetic demo OK:", demo_dir / "report.json")

    if "frozen" in splits:
        out = args.output / "frozen"
        eval_frozen(
            SimpleNamespace(
                data=field_dir,
                geometry=None,
                output=out,
                variant="both",
                baselines=False,
                lpips=args.lpips,
                device=args.device,
                threads=args.threads,
                limit=args.limit,
                save_images=save_images,
            )
        )
        results["frozen"] = json.loads((out / "summary.json").read_text(encoding="utf-8"))

    if "commands" in splits:
        out = args.output / "commands"
        eval_commands(field_dir, out, 0, args.command_stop, save_images=save_images)
        results["commands_dir"] = str(out)

    if "mobility" in splits:
        out = args.output / "mobility"
        eval_mobility(field_dir, out, args.routes, save_images=save_images)
        results["mobility_dir"] = str(out)

    if "public" in splits:
        if rf3dgs_dir is None:
            raise ValueError("--rf3dgs-dir is required when examples/rf3dgs_public is absent")
        out = args.output / "public"
        m = field_dir / "models"
        eval_public(
            SimpleNamespace(
                dataset=rf3dgs_dir,
                geometry=m / "lobby.field.npz",
                weights=m / "WT8_point.pt",
                correction=m / "V20_plain_12000.pt",
                coherent=None,
                energy=m / "V22_energy.pt",
                energy_mode="both",
                mvdr_engine="direct",
                loading="learned",
                replay=None,
                output=out,
                save_images=save_images,
                lpips=args.lpips,
                limit=args.public_limit,
                threads=args.threads,
                device=args.device,
            )
        )
        results["public"] = json.loads((out / "summary.json").read_text(encoding="utf-8"))

    fig_data = args.data_dir / "figure_inputs" if (args.data_dir / "figure_inputs").is_dir() else args.data_dir
    if (fig_data / "panels.npz").is_file():
        fig_out = args.output / "figures"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "reproduce_figures.py"),
                "--data-dir",
                str(args.data_dir),
                "--eval-dir",
                str(args.output),
                "--output",
                str(fig_out),
            ],
            check=True,
        )
        for task, names in TASK_FIGURES.items():
            if task in splits:
                tdir = args.output / task
                for fig in names:
                    src = fig_out / f"{fig}.png"
                    if src.is_file():
                        shutil.copy2(src, tdir / f"overview_{fig}.png")
        results["figures_dir"] = str(fig_out)

    (args.output / "run_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Saved evaluation summary to", args.output / "run_summary.json")


if __name__ == "__main__":
    main()
