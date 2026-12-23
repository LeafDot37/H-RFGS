"""Build a cached optical support archive (*.field.npz) from physical 3D Gaussians."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrfgs.support import build_support  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--geometry",
        type=Path,
        required=True,
        help="Input physical Gaussians (.ply, .pth checkpoint, or .npz)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/retrain/lobby.field.npz"),
        help="Destination *.field.npz file",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.overwrite and args.output.exists():
        args.output.unlink()
    n_planes, n_surfels = build_support(args.geometry, args.output)
    print(f"Built optical support {args.output}: {n_planes} planes, {n_surfels} surface elements.")


if __name__ == "__main__":
    main()
