"""Serialize the fixed RF support once. No camera images or original Gaussian checkpoint are saved."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import torch

from .geometry import _blockage, make_scene, optical_input, simplify


FEATURES = ("center", "normal", "conf", "alpha", "low", "extent", "volume", "step")


def build_support(geometry, destination):
    """Bake surface statistics, local reflector supports, and soft visibility grids."""
    dst = Path(destination)
    if not dst.name.endswith(".field.npz") or dst.exists():
        raise ValueError("Use a new output path ending in .field.npz")
    data = optical_input(geometry)
    planes, low, step, volumes = make_scene(data, return_tables=True)
    if not planes:
        raise ValueError("No supported reflection planes")
    surface = simplify(data, "cpu")
    payload = {f"surface_{k}": surface[k].numpy() for k in FEATURES}
    payload.update(
        version=np.int32(1),
        density_origin=low,
        density_step=np.float64(step),
        density0=volumes[0],
        density1=volumes[1],
        axes=np.asarray([p[0] for p in planes], dtype=np.int8),
        levels=np.asarray([p[1] for p in planes], dtype=np.float64),
    )
    for j, (_, _, cloud, _) in enumerate(planes):
        payload[f"support_{j}"] = cloud
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    return len(planes), len(surface["center"])


def load_support(path, device="cpu"):
    """Restore numeric arrays only. Rebuild each nearest-neighbor index in order."""
    with np.load(path, allow_pickle=False) as a:
        if int(a["version"]) != 1:
            raise ValueError("Unknown support schema")
        axes, levels = a["axes"], a["levels"]
        if axes.ndim != 1 or axes.shape != levels.shape or not (1 <= len(axes) <= 27):
            raise ValueError("Malformed plane metadata")
        planes = []
        for j, (axis, level) in enumerate(zip(axes, levels)):
            k = int(axis)
            cloud = a[f"support_{j}"]
            if (
                k not in range(3)
                or cloud.ndim != 2
                or cloud.shape[1] != 3
                or len(cloud) < 12
            ):
                raise ValueError("Malformed plane support")
            index = cKDTree(cloud[:, [d for d in range(3) if d != k]])
            planes.append((k, float(level), cloud, index))
        grids = [a["density0"], a["density1"]]
        if grids[0].ndim != 3 or grids[0].shape != grids[1].shape:
            raise ValueError("Inconsistent visibility grids")
        block = _blockage(a["density_origin"], float(a["density_step"]), grids)
        arrays = {k: a[f"surface_{k}"] for k in FEATURES}
        n = len(arrays["center"])
        if (
            not n
            or arrays["center"].shape != (n, 3)
            or arrays["normal"].shape != (n, 3)
        ):
            raise ValueError("Malformed surface support")
        if arrays["conf"].shape != (n,) or arrays["alpha"].shape != (n,):
            raise ValueError("Inconsistent surface attributes")
        if arrays["volume"].ndim != 4 or arrays["volume"].shape[0] != 2:
            raise ValueError("Bad surface density shape")
        if not all(np.isfinite(v).all() for v in [*arrays.values(), *grids, levels]):
            raise ValueError("Invalid data in support arrays")
        surface = {
            k: torch.as_tensor(v, dtype=torch.float32, device=device)
            for k, v in arrays.items()
        }
    return (planes, block), surface


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "geometry", type=Path, help="Visual 3DGS checkpoint or x/alpha/normal NPZ"
    )
    p.add_argument("output", type=Path, help="A new *.field.npz file")
    args = p.parse_args()
    n, m = build_support(args.geometry, args.output)
    print(f"Saved {n} plane supports and {m} surface elements to {args.output}")


if __name__ == "__main__":
    main()
