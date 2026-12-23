"""Run end-to-end H-RFGS verification and paper benchmark evaluations."""

from __future__ import annotations

import argparse
import json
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
        help="Optional path to external RF-3DGS_dataset for the 640-view public test",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/eval"))
    parser.add_argument(
        "--split",
        nargs="+",
        choices=["demo", "frozen", "commands", "mobility", "public", "all"],
        default=["demo"],
    )
    parser.add_argument("--limit", type=int, default=768, help="Max links for frozen split (default 768)")
    parser.add_argument("--routes", nargs="+", type=int, default=list(range(10)), help="Mobility routes (0..9)")
    parser.add_argument("--command-stop", type=int, default=512, help="Upper bound in [1, 512] for commands split")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lpips", action="store_true")
    args = parser.parse_args()

    splits = set(args.split)
    if "all" in splits:
        splits = {"demo", "frozen", "commands", "mobility"}
        if args.rf3dgs_dir is not None:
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
            )
        )
        results["frozen"] = json.loads((out / "summary.json").read_text(encoding="utf-8"))

    if "commands" in splits:
        out = args.output / "commands"
        eval_commands(field_dir, out, 0, args.command_stop)
        results["commands_dir"] = str(out)

    if "mobility" in splits:
        out = args.output / "mobility"
        eval_mobility(field_dir, out, args.routes)
        results["mobility_dir"] = str(out)

    if "public" in splits:
        if args.rf3dgs_dir is None:
            raise ValueError("--rf3dgs-dir is required when running --split public")
        out = args.output / "public"
        m = field_dir / "models"
        eval_public(
            SimpleNamespace(
                dataset=args.rf3dgs_dir,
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
                save_images=False,
                lpips=args.lpips,
                limit=640,
                threads=args.threads,
                device=args.device,
            )
        )
        results["public"] = json.loads((out / "summary.json").read_text(encoding="utf-8"))

    (args.output / "run_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Saved evaluation summary to", args.output / "run_summary.json")


if __name__ == "__main__":
    main()
