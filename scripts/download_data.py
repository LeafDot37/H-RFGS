"""Download and verify H-RFGS datasets from ModelScope (LeafDot37/H-RFGS)."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path


REPO_ID = "LeafDot37/H-RFGS"

QUICK_PATTERNS = [
    "README.md",
    "figure_inputs/*",
    "field_v1/manifest.json",
    "field_v1/SHA256SUMS",
    "field_v1/index/*",
    "field_v1/models/*",
    "field_v1/records/*",
]

EVAL_PATTERNS = QUICK_PATTERNS + [
    "field_v1/labels/axes/frozen-*.zip",
    "field_v1/labels/beam/sealed-*.zip",
    "field_v1/labels/shift/local_test-*.zip",
    "field_v1/labels/gram/*",
]

TRAIN_PATTERNS = QUICK_PATTERNS + [
    "physical_gaussians/*",
    "field_v1/labels/base/*",
    "field_v1/labels/wide/*",
    "field_v1/labels/axes/train_*",
    "field_v1/labels/probes/*",
]


def verify_sha256(field_dir: Path) -> tuple[int, int]:
    """Verify every present file listed in field_v1/SHA256SUMS."""
    sums_path = field_dir / "SHA256SUMS"
    if not sums_path.is_file():
        return 0, 0
    checked = 0
    missing = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split(None, 1)
        rel = rel.strip()
        target = field_dir / rel
        if not target.is_file():
            missing += 1
            continue
        h = hashlib.sha256()
        with target.open("rb") as fp:
            for chunk in iter(lambda: fp.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch on {target}")
        checked += 1
    return checked, missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument(
        "--subset",
        choices=["quick", "eval", "train", "full"],
        default="quick",
        help="quick (~120 MB), eval (~2.2 GB), train (~4.8 GB: adds point_cloud.ply + training labels), or full (~7.7 GB)",
    )
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    from modelscope.hub.snapshot_download import snapshot_download

    allow = None
    if args.subset == "quick":
        allow = QUICK_PATTERNS
    elif args.subset == "eval":
        allow = EVAL_PATTERNS
    elif args.subset == "train":
        allow = TRAIN_PATTERNS

    args.output.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None
    for attempt in range(1, args.retries + 1):
        try:
            local = Path(
                snapshot_download(
                    repo_id=REPO_ID,
                    repo_type="dataset",
                    local_dir=str(args.output.resolve()),
                    allow_patterns=allow,
                    max_workers=args.max_workers,
                )
            )
            break
        except Exception as exc:
            last_exc = exc
            if attempt == args.retries:
                raise
            wait = 2.0 * attempt
            print(f"Download attempt {attempt} failed ({exc}); retrying in {wait:.0f}s...")
            time.sleep(wait)
    else:  # pragma: no cover
        raise RuntimeError(f"Download failed: {last_exc}")
    print(f"Downloaded {REPO_ID} ({args.subset}) to {local}")
    if not args.skip_verify:
        checked, missing = verify_sha256(local / "field_v1")
        print(f"Verified {checked} files against field_v1/SHA256SUMS ({missing} not in this subset).")
        pg_dir = local / "physical_gaussians"
        if (pg_dir / "SHA256SUMS").is_file():
            pg_checked, pg_missing = verify_sha256(pg_dir)
            print(f"Verified {pg_checked} files against physical_gaussians/SHA256SUMS ({pg_missing} missing).")


if __name__ == "__main__":
    main()
