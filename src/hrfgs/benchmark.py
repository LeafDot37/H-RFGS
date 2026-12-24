"""Reproduce the published 640-view RGB comparison, or score a saved offline replay.

The official TX is held fixed here. Use the field API or query subcommand to move it.
Ground-truth images are read by the metric function, after each model prediction.
"""

from __future__ import annotations
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .operators import read_colmap_poses
from .compare import save_compare_row
from .field import FieldModel
from .optical import OpticalRenderer
from .render import SpectrumRenderer

TX = (6.905, 0.0, 0.287)
MODES = ("CBF", "MVDR")


def digest(path):
    h = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_spectra(dataset: Path):
    """Locate either external RF-3DGS_dataset or packaged examples/rf3dgs_public."""
    ext = dataset / "training-rf-spectrum"
    if (ext / "3dgs_CBF_100").is_dir():
        return ext, False
    if (dataset / "CBF" / "gt").is_dir() and (dataset / "test_index.txt").is_file():
        return dataset, True
    raise FileNotFoundError(
        f"Expected training-rf-spectrum/3dgs_CBF_100 or CBF/gt + test_index.txt under {dataset}"
    )


def test_views(spectra, packaged=False):
    indices = []
    for key in MODES:
        p = spectra if packaged else (spectra / f"3dgs_{key}_100")
        ids = (p / "test_index.txt").read_text().split()
        train = (p / "train_index.txt").read_text().split()
        if (
            len(ids) != 640
            or len(set(ids)) != 640
            or any(not s.isdigit() or len(s) != 5 for s in ids)
        ):
            raise ValueError("Expected 640 distinct five-digit test view IDs")
        if set(train) & set(ids) or len(set(train)) != 2560:
            raise ValueError(
                "RF training and evaluation indices do not match the reference protocol"
            )
        indices.append(ids)
    if set(indices[0]) != set(indices[1]):
        raise ValueError("CBF and MVDR test sets differ")
    if len({(int(v) - 1) // 4 for v in indices[0]}) != 160:
        raise ValueError("Unexpected number of physical RX sites")
    return indices[0]


def rgb(a, device):
    if a.dtype != np.uint8 or a.shape != (200, 300, 3):
        raise ValueError("Expected uint8 RGB image of shape [200,300,3]")
    return torch.as_tensor(a.copy(), device=device).permute(2, 0, 1)[None].float() / 255.0


def psnr_ssim(pred, truth):
    """Per-RGB-image PSNR and SSIM, using the experiment's zero-padded Gaussian window."""
    err = (pred - truth).square().mean()
    psnr = -10.0 * torch.log10(err.clamp_min(1.0e-16))
    d = torch.arange(-5, 6, dtype=pred.dtype, device=pred.device)
    kernel = (-d.square() / 4.5).softmax(0)
    window = torch.outer(kernel, kernel)[None, None].expand(3, 1, 11, 11).contiguous()
    fields = torch.cat([pred, truth, pred.square(), truth.square(), pred * truth])
    a, b, aa, bb, ab = F.conv2d(fields, window, padding=5, groups=3).unbind()
    avg = (2 * a * b + 1.0e-4) / (a.square() + b.square() + 1.0e-4)
    contrast = (2 * (ab - a * b) + 9.0e-4) / (aa - a.square() + bb - b.square() + 9.0e-4)
    return float(psnr), float((avg * contrast).mean())


def measure(image, truth, device, perceptual):
    with Image.open(truth) as im:
        target = rgb(np.asarray(im.convert("RGB")), device)
    pred = rgb(image, device)
    psnr, ssim = psnr_ssim(pred, target)
    row = {"psnr": psnr, "ssim": ssim}
    if perceptual is not None:
        row["lpips"] = float(perceptual(pred, target).mean())
    if not np.isfinite(list(row.values())).all():
        raise FloatingPointError("Invalid image metric")
    return row


def predictor(opts, spectra, ids, packaged=False):
    if opts.replay:
        if (
            any((opts.geometry, opts.weights, opts.correction, opts.coherent, opts.energy))
            or opts.energy_mode != "both"
            or opts.mvdr_engine != "direct"
            or opts.loading != "learned"
        ):
            raise ValueError("Choose a saved replay or trained weights")
        manifest = json.loads((opts.replay / "run.json").read_text(encoding="utf-8"))
        if not np.allclose(manifest["tx"], TX, rtol=0.0, atol=1.0e-7):
            raise ValueError("Replay has another TX")

        def predict(key):
            with np.load(opts.replay / (key + ".npz"), allow_pickle=False) as record:
                return {s: record[s.lower() + "_rgb"] for s in MODES}

        return predict, {"source": "replay", "run": manifest}
    if not opts.geometry or not opts.weights:
        raise ValueError("Need --geometry and --weights")
    paths = {
        k: getattr(opts, k)
        for k in ("weights", "geometry", "correction", "coherent", "energy")
        if getattr(opts, k)
    }
    for key, path in paths.items():
        if key == "geometry":
            continue
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if set(ids) & {str(v) for _, v in ck.get("training", [])}:
            raise ValueError(f"{key} contains official test views among its training poses")
    model = FieldModel(
        opts.geometry,
        opts.weights,
        opts.correction,
        device=opts.device,
        coherent=opts.coherent,
        energy=opts.energy,
        energy_mode=opts.energy_mode,
    )
    field = model.illuminate(TX)
    poses = read_colmap_poses(spectra if packaged else (spectra / "3dgs_CBF_100"))
    renderer = SpectrumRenderer(opts.device, engine=opts.mvdr_engine, loading=opts.loading)

    def predict(key):
        link = field.query(*poses[int(key)])
        pred = renderer.render(link)
        return {s: pred[s.lower() + "_rgb"].cpu().numpy() for s in MODES}

    info = {
        "source": "field",
        "files": {k: {"name": p.name, "sha256": digest(p)} for k, p in paths.items()},
        "display_db": model.scale,
        "projection": model.projection,
        "mvdr_engine": opts.mvdr_engine,
        "loading": opts.loading,
        "energy_mode": opts.energy_mode if opts.energy else None,
    }
    return predict, info


@torch.no_grad()
def run(opts):
    torch.set_num_threads(opts.threads)
    start = time.monotonic()
    spectra, packaged = resolve_spectra(opts.dataset)
    ids = test_views(spectra, packaged)
    if not 1 <= opts.limit <= len(ids):
        raise ValueError("Limit must be between 1 and 640")
    perceptual = None
    if opts.lpips:
        from .perceptual import VGGScore

        perceptual = VGGScore().eval().to(opts.device)
    predict, meta = predictor(opts, spectra, ids, packaged)
    opt_renderer, poses_opt = None, None
    if opts.save_images:
        poses_opt = read_colmap_poses(spectra if packaged else (spectra / "3dgs_CBF_100"))
        data_hint = opts.geometry.parent.parent if opts.geometry else opts.dataset
        opt_renderer = OpticalRenderer.from_data_dir(data_dir=data_hint, geometry_path=opts.geometry)
    out = opts.output
    out.mkdir(parents=True, exist_ok=True)
    info = {
        "tx_m": TX,
        "input": meta,
        "device": opts.device,
        "torch": str(torch.__version__),
        "split_sha256": sha256("\n".join(ids).encode()).hexdigest(),
        "views": opts.limit,
        "lpips": "VGG-0.1" if opts.lpips else None,
    }
    dst = out / "config.json"
    if dst.exists() and json.loads(dst.read_text()) != json.loads(json.dumps(info)):
        raise ValueError("Output directory belongs to a different evaluation")
    dst.write_text(json.dumps(info, indent=2))
    rows = []
    partial = out / "per_view.csv.partial"
    with partial.open("w", newline="", encoding="utf-8") as f:
        for i, key in enumerate(ids[: opts.limit], 1):
            images = predict(key)
            row = {"view": key}
            gt_rgb = {}
            for s in MODES:
                file = (spectra / s / "gt" / (key + ".png")) if packaged else (spectra / f"3dgs_{s}_100/images" / (key + ".png"))
                values = measure(images[s], file, opts.device, perceptual)
                row.update({s.lower() + "_" + k: v for k, v in values.items()})
                if opts.save_images:
                    d_renders = out / s / "renders"
                    d_gt = out / s / "gt"
                    d_renders.mkdir(parents=True, exist_ok=True)
                    d_gt.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(images[s]).save(d_renders / (key + ".png"))
                    with Image.open(file) as gt_im:
                        gt_im.save(d_gt / (key + ".png"))
                        gt_rgb[s] = np.asarray(gt_im.convert("RGB"))
            if opts.save_images:
                save_compare_row(
                    out / "compare" / f"{key}.png",
                    view_id=key,
                    cb_gt=gt_rgb["CBF"],
                    cb_pred=images["CBF"],
                    mv_gt=gt_rgb["MVDR"],
                    mv_pred=images["MVDR"],
                    optical=opt_renderer.render(*poses_opt[int(key)]),
                    cb_psnr=row["cbf_psnr"],
                    mv_psnr=row["mvdr_psnr"],
                )
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            if i == 1 or i % 32 == 0:
                f.flush()
                print(i, opts.limit, round(time.monotonic() - start, 1), flush=True)
    partial.replace(out / "per_view.csv")
    report = {"views": len(rows), "complete": len(rows) == len(ids)}
    report.update({key: float(np.mean([r[key] for r in rows])) for key in rows[0] if key != "view"})
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True, help="Path to RF-3DGS_dataset")
    p.add_argument("--geometry", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--filter", dest="correction", type=Path)
    p.add_argument("--coherent", type=Path)
    p.add_argument("--energy", type=Path)
    p.add_argument("--energy-mode", choices=["both", "delay", "dominant"], default="both")
    p.add_argument("--replay", type=Path, help="Existing run.json and one RGB .npz per view")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--save-images", action="store_true")
    p.add_argument(
        "--lpips",
        action="store_true",
        help="Use benchmark VGG LPIPS, fetching its public weights if absent",
    )
    p.add_argument("--limit", type=int, default=640)
    p.add_argument("--mvdr-engine", choices=["direct", "lag"], default="direct")
    p.add_argument(
        "--loading",
        choices=["learned", "fixed", "strict"],
        default="learned",
        help="Use the trained relative loading, a fixed 1e-6, or a checked unregularized solve",
    )
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
