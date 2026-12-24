"""Paired side-by-side comparison row generator with RX optical view, CBF, and MVDR renders."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK = (18, 46, 64)
MUT = (66, 92, 109)
LINE = (182, 199, 206)
TEAL = (0, 121, 105)
WHITE = (255, 255, 255)
PANEL_BG = (242, 245, 247)

TILE_W = 240
TILE_H = 160


@lru_cache(maxsize=8)
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"]
        if bold
        else ["arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        from matplotlib import font_manager

        path = font_manager.findfont(
            font_manager.FontProperties(family="sans-serif", weight="bold" if bold else "normal")
        )
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def rgb_psnr(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
    """Compute per-image RGB PSNR in dB from uint8 images."""
    diff = (pred_rgb.astype(np.float64) - gt_rgb.astype(np.float64)) / 255.0
    mse = float(np.mean(diff * diff))
    return float(-10.0 * np.log10(max(1.0e-16, mse)))


def _format_id_lines(view_id: str, subtitle: str | None = None) -> list[str]:
    text = str(view_id)
    if "_" in text:
        parts = text.split("_")
        if len(parts) <= 2:
            lines = parts
        else:
            lines = ["_".join(parts[k : k + 2]) for k in range(0, len(parts), 2)]
    else:
        lines = [text]
    if subtitle:
        lines.append(str(subtitle))
    return lines


@lru_cache(maxsize=4)
def _layout_template(tile_w: int = TILE_W, tile_h: int = TILE_H) -> tuple[Image.Image, dict[str, int]]:
    id_x0 = 12
    id_w = 132
    x_opt = id_x0 + id_w + 10
    gap_opt = 18
    x_cb_gt = x_opt + tile_w + gap_opt
    gap_in = 6
    x_cb_pred = x_cb_gt + tile_w + gap_in
    gap_grp = 18
    x_mv_gt = x_cb_pred + tile_w + gap_grp
    x_mv_pred = x_mv_gt + tile_w + gap_in
    x_met_0 = x_mv_pred + tile_w + 16
    col_w = 68
    x_cb_val = x_met_0 + col_w // 2
    x_mv_val = x_met_0 + col_w + col_w // 2
    width = x_met_0 + 2 * col_w + 12
    y_img = 48
    height = y_img + tile_h + 8

    canvas = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(canvas)
    f_band = _font(16, bold=True)
    f_sub = _font(15, bold=False)
    f_sub_b = _font(15, bold=True)

    rx_mid = (id_x0 + x_opt + tile_w) / 2
    draw.text((rx_mid, 14), "RX view", fill=INK, font=f_band, anchor="mm")
    draw.line([(id_x0, 24), (x_opt + tile_w, 24)], fill=LINE, width=2)

    cb_mid = (x_cb_gt + x_cb_pred + tile_w) / 2
    draw.text((cb_mid, 14), "Conventional beamforming", fill=INK, font=f_band, anchor="mm")
    draw.line([(x_cb_gt, 24), (x_cb_pred + tile_w, 24)], fill=LINE, width=2)

    mv_mid = (x_mv_gt + x_mv_pred + tile_w) / 2
    draw.text((mv_mid, 14), "MVDR", fill=INK, font=f_band, anchor="mm")
    draw.line([(x_mv_gt, 24), (x_mv_pred + tile_w, 24)], fill=LINE, width=2)

    met_mid = (x_cb_val + x_mv_val) / 2
    draw.text((met_mid, 14), "PSNR (dB)", fill=INK, font=f_band, anchor="mm")
    draw.line([(x_met_0, 24), (x_met_0 + 2 * col_w, 24)], fill=LINE, width=2)

    draw.text((id_x0 + id_w / 2, 36), "ID", fill=MUT, font=f_sub_b, anchor="mm")
    draw.text((x_opt + tile_w / 2, 36), "Optical", fill=INK, font=f_sub, anchor="mm")
    draw.text((x_cb_gt + tile_w / 2, 36), "Reference", fill=INK, font=f_sub, anchor="mm")
    draw.text((x_cb_pred + tile_w / 2, 36), "H-RFGS", fill=TEAL, font=f_sub_b, anchor="mm")
    draw.text((x_mv_gt + tile_w / 2, 36), "Reference", fill=INK, font=f_sub, anchor="mm")
    draw.text((x_mv_pred + tile_w / 2, 36), "H-RFGS", fill=TEAL, font=f_sub_b, anchor="mm")
    draw.text((x_cb_val, 36), "CBF", fill=INK, font=f_sub_b, anchor="mm")
    draw.text((x_mv_val, 36), "MVDR", fill=INK, font=f_sub_b, anchor="mm")

    coords = dict(
        id_mid=id_x0 + id_w // 2,
        x_opt=x_opt,
        x_cb_gt=x_cb_gt,
        x_cb_pred=x_cb_pred,
        x_mv_gt=x_mv_gt,
        x_mv_pred=x_mv_pred,
        x_cb_val=x_cb_val,
        x_mv_val=x_mv_val,
        y_img=y_img,
        tile_w=tile_w,
        tile_h=tile_h,
    )
    return canvas, coords


def _fit_tile(arr: np.ndarray, tile_w: int, tile_h: int) -> Image.Image:
    im = Image.fromarray(arr)
    if im.size != (tile_w, tile_h):
        im = im.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
    return im


def render_compare_row(
    view_id: str,
    cb_gt: np.ndarray,
    cb_pred: np.ndarray,
    mv_gt: np.ndarray,
    mv_pred: np.ndarray,
    optical: np.ndarray | None = None,
    cb_psnr: float | None = None,
    mv_psnr: float | None = None,
    subtitle: str | None = None,
) -> Image.Image:
    """Compose one horizontal comparison row with Optical, CBF pair, MVDR pair, and PSNR."""
    if cb_psnr is None:
        cb_psnr = rgb_psnr(cb_pred, cb_gt)
    if mv_psnr is None:
        mv_psnr = rgb_psnr(mv_pred, mv_gt)

    template, c = _layout_template(TILE_W, TILE_H)
    canvas = template.copy()
    draw = ImageDraw.Draw(canvas)

    f_id = _font(16, bold=True)
    f_id_sub = _font(14, bold=False)
    f_val = _font(16, bold=True)

    y_img = c["y_img"]
    if optical is not None:
        canvas.paste(_fit_tile(optical, c["tile_w"], c["tile_h"]), (c["x_opt"], y_img))
    else:
        draw.rectangle(
            [c["x_opt"], y_img, c["x_opt"] + c["tile_w"] - 1, y_img + c["tile_h"] - 1],
            fill=PANEL_BG,
            outline=LINE,
        )
        draw.text(
            (c["x_opt"] + c["tile_w"] / 2, y_img + c["tile_h"] / 2),
            "Optical N/A",
            fill=MUT,
            font=f_id_sub,
            anchor="mm",
        )

    for x, arr in (
        (c["x_cb_gt"], cb_gt),
        (c["x_cb_pred"], cb_pred),
        (c["x_mv_gt"], mv_gt),
        (c["x_mv_pred"], mv_pred),
    ):
        canvas.paste(_fit_tile(arr, c["tile_w"], c["tile_h"]), (x, y_img))

    id_lines = _format_id_lines(view_id, subtitle)
    cy = y_img + c["tile_h"] / 2
    line_h = 20
    start_y = cy - (len(id_lines) - 1) * line_h / 2
    for idx, line in enumerate(id_lines):
        is_sub = subtitle is not None and idx == len(id_lines) - 1
        draw.text(
            (c["id_mid"], start_y + idx * line_h),
            line,
            fill=MUT if is_sub else INK,
            font=f_id_sub if is_sub else f_id,
            anchor="mm",
        )

    draw.text((c["x_cb_val"], cy), f"{cb_psnr:.2f}", fill=TEAL, font=f_val, anchor="mm")
    draw.text((c["x_mv_val"], cy), f"{mv_psnr:.2f}", fill=TEAL, font=f_val, anchor="mm")
    return canvas


def save_compare_row(
    dest: Path,
    view_id: str,
    cb_gt: np.ndarray,
    cb_pred: np.ndarray,
    mv_gt: np.ndarray,
    mv_pred: np.ndarray,
    optical: np.ndarray | None = None,
    cb_psnr: float | None = None,
    mv_psnr: float | None = None,
    subtitle: str | None = None,
) -> Path:
    """Render and save a paired comparison row PNG."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    row = render_compare_row(
        view_id=view_id,
        cb_gt=cb_gt,
        cb_pred=cb_pred,
        mv_gt=mv_gt,
        mv_pred=mv_pred,
        optical=optical,
        cb_psnr=cb_psnr,
        mv_psnr=mv_psnr,
        subtitle=subtitle,
    )
    row.save(dest, compress_level=3)
    return dest


def _resolve_optical(stem: str, optical_dir: Path | None) -> np.ndarray | None:
    if optical_dir is None:
        return None
    for candidate in _optical_candidates(stem, optical_dir):
        if candidate.is_file():
            with Image.open(candidate) as im:
                return np.asarray(im.convert("RGB"))
    return None


def _optical_candidates(stem: str, optical_dir: Path) -> list[Path]:
    parts = stem.split("_")
    cands = [optical_dir / f"{stem}.png"]
    if len(parts) >= 2:
        cands.append(optical_dir / f"{parts[1].zfill(5)}.png")
        cands.append(optical_dir / f"{parts[1]}.png")
    cands.append(optical_dir / f"{stem.zfill(5)}.png")
    return cands


def _populate_one(job: tuple[str, str, str | None, str | None, bool]) -> int:
    root_s, stem, opt_s, subtitle, overwrite = job
    root = Path(root_s)
    dest = root / "compare" / f"{stem}.png"
    if not overwrite and dest.is_file():
        return 0
    opt = _resolve_optical(stem, Path(opt_s) if opt_s else None)
    with (
        Image.open(root / "CBF" / "gt" / f"{stem}.png") as im_cg,
        Image.open(root / "CBF" / "renders" / f"{stem}.png") as im_cp,
        Image.open(root / "MVDR" / "gt" / f"{stem}.png") as im_mg,
        Image.open(root / "MVDR" / "renders" / f"{stem}.png") as im_mp,
    ):
        save_compare_row(
            dest,
            view_id=stem,
            cb_gt=np.asarray(im_cg.convert("RGB")),
            cb_pred=np.asarray(im_cp.convert("RGB")),
            mv_gt=np.asarray(im_mg.convert("RGB")),
            mv_pred=np.asarray(im_mp.convert("RGB")),
            optical=opt,
            subtitle=subtitle,
        )
    return 1


def populate_compare_dir(
    root_dir: Path,
    optical_dir: Path | None = None,
    subtitle: str | None = None,
    workers: int = 1,
    overwrite: bool = False,
) -> int:
    """Generate compare/<stem>.png for every view present in CBF/{gt,renders} & MVDR/{gt,renders}."""
    root_dir = Path(root_dir)
    cb_gt_dir = root_dir / "CBF" / "gt"
    cb_pred_dir = root_dir / "CBF" / "renders"
    mv_gt_dir = root_dir / "MVDR" / "gt"
    mv_pred_dir = root_dir / "MVDR" / "renders"
    if not all(d.is_dir() for d in (cb_gt_dir, cb_pred_dir, mv_gt_dir, mv_pred_dir)):
        raise FileNotFoundError(f"Expected CBF/{{gt,renders}} and MVDR/{{gt,renders}} in {root_dir}")
    (root_dir / "compare").mkdir(parents=True, exist_ok=True)
    opt_s = str(optical_dir) if optical_dir is not None else None
    jobs = [
        (str(root_dir), p.stem, opt_s, subtitle, overwrite)
        for p in sorted(cb_pred_dir.glob("*.png"))
        if (cb_gt_dir / p.name).is_file()
        and (mv_gt_dir / p.name).is_file()
        and (mv_pred_dir / p.name).is_file()
    ]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return sum(ex.map(_populate_one, jobs, chunksize=16))
    return sum(_populate_one(job) for job in jobs)
