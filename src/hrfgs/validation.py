"""Re-evaluate frozen simulator links from physical queries and numeric labels.

Predictions and feedback-free transmit choices are computed before opening each
label. The second probe and the exhaustive DFT scan are scored separately.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from . import FieldModel, Panel, SpectrumRenderer
from .benchmark import psnr_ssim
from .compare import save_compare_row
from .operators import compute_angle_matrices, element_positions
from .optical import OpticalRenderer

D = "cpu"


def pilot(seed):
    # The commanded beam is known even without an RF path or measurement.
    rng = np.random.default_rng([231218, seed])
    alpha, beta = np.deg2rad(rng.uniform([-55.0, -26.0], [55.0, 26.0]))
    y, z = element_positions(4, 4)
    phase = -2 * np.pi * (y * np.sin(alpha) * np.cos(beta) + z * np.sin(beta))
    return torch.as_tensor(np.exp(1j * phase) / 4.0, device=D, dtype=torch.complex64)


def dft():
    j = np.arange(4)
    a = np.exp(-2j * np.pi * j[:, None] * j[None, :] / 4.0) / 2.0
    return torch.as_tensor(np.kron(a, a), device=D)


def candidates(link, panel, tx, rx):
    direct = torch.as_tensor(np.asarray(rx) - tx, device=D, dtype=torch.float32)
    los = panel.factors(F.normalize(direct[None], dim=1))[1:, 0].conj()
    w = link.probes(2)
    phase = link.probes(2, phase_only=True)
    bits = link.probes(2, phase_bits=3)
    DFT = dft()
    idx = link.powers(DFT).argmax()
    return dict(
        w=w[0],
        runner=w[1],
        phase=phase[0],
        phase_runner=phase[1],
        bits=bits[0],
        bits_runner=bits[1],
        los=los / los.norm(),
        uniform=DFT[0],
        dft_pred=DFT[idx],
    )


def beam_stats(q, beams, link):
    q = q.cdouble()
    q = (q + q.mH) * 0.5
    true_max = torch.linalg.eigvalsh(q)[-1]

    def errors(w):
        w = F.normalize(w.cdouble(), dim=1)
        power = ((w @ q.T) * w.conj()).sum(1).real
        return 10.0 * (true_max / power.clamp_min(1.0e-35)).clamp_min(1.0).log10()

    regret = errors(torch.stack(list(beams.values())))
    out = {name: float(v) for name, v in zip(beams, regret)}
    out["dft16"] = float(errors(dft()).min())
    out["two"] = min(out["w"], out["runner"])
    out["capture"] = 10.0 ** (-0.1 * out["w"])
    m = link.gram()
    norm = lambda u: u / u.trace().real
    out["q_rel"] = float((norm(m) - norm(q)).norm() / norm(q).norm())
    out["rank1"] = float(true_max / q.trace().real)
    out["eig_gap"] = float(1 - torch.linalg.eigvalsh(q)[-2] / true_max)
    return out


class Metrics:
    def __init__(self, lpips=False):
        self.renderer = SpectrumRenderer(D)
        self.lp = None
        if lpips:
            from .perceptual import VGGScore

            self.lp = VGGScore().eval().to(D)
        th, ph = compute_angle_matrices()
        v = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
        self.direction = F.normalize(
            torch.as_tensor(v.reshape(-1, 3), device=D, dtype=torch.float64), dim=1
        )

    def compare(self, image, cb, db, pd, ref, step):
        a = {}

        def rgb(img):
            return self.renderer.rgb(img).permute(2, 0, 1)[None].float() / 255.0

        for key, p, t in [("cb", image["cbf"], cb), ("mv", image["mvdr_db"], db)]:
            raw = p[::step, ::step]
            assert raw.shape == t.shape
            a[key + "_mae"] = float((raw - t).abs().mean())
            if step != 1:
                continue
            f, g = raw.argmax(), t.argmax()
            z = self.direction[f] @ self.direction[g]
            a[key + "_deg"] = float(torch.rad2deg(torch.acos(z.clamp(-1.0, 1.0))))
            a[key + "_peak"] = float(
                torch.hypot((f // 300 - g // 300).float(), (f % 300 - g % 300).float())
            )
            unit = lambda x: (
                x if key == "cb" else ((x - ref[0]) / (ref[1] - ref[0])).clamp(0, 1)
            )
            x, y = unit(raw), unit(t)
            a[key + "_corr"] = float(
                F.cosine_similarity(
                    (x - x.mean()).flatten(), (y - y.mean()).flatten(), dim=0
                )
            )
            p, g = rgb(x), rgb(y)
            a[key + "_rgb"], a[key + "_ssim"] = psnr_ssim(p, g)
            if self.lp is not None:
                a[key + "_lp"] = float(self.lp(p, g).mean())
        p = image["delay_power"]
        assert p.sum() > 0 and pd.sum() > 0
        a["abs_db"] = float(10.0 * torch.log10(p.sum() / pd.sum()).abs())
        a["w1_ns"] = float(0.5 * (p / p.sum() - pd / pd.sum()).cumsum(0).abs().sum())
        a["delay_corr"] = float(
            F.cosine_similarity(p - p.mean(), pd - pd.mean(), dim=0)
        )
        return a


def build_model(root, name, device="cpu", geometry=None):
    m = Path(root) / "models"
    common = (geometry or m / "lobby.field.npz", m / "WT8_point.pt")
    if name == "panel":
        return FieldModel(
            *common,
            m / "P26_set_2.pt",
            projection="balanced",
            calibration=m / "P19_joint.pt",
            device=device,
        )
    if name == "iso":
        return FieldModel(
            *common, m / "V20_plain_12000.pt", energy=m / "V22_energy.pt", device=device
        )
    if name == "iso_base":
        return FieldModel(*common, m / "V20_plain_12000.pt", device=device)
    if name == "panel_base":
        return FieldModel(*common, device=device)
    raise ValueError("Invalid configuration")


def load_record(root, row):
    path = (root / row["archive"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Invalid archive path")
    with ZipFile(path) as file:
        item = file.getinfo(row["member"])
        if item.file_size != int(row["bytes"]) or item.file_size > 30_000_000:
            raise ValueError("Unexpected member length")
        raw = file.read(item)
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Bad record hash")
    return np.load(io.BytesIO(raw), allow_pickle=False)


def summarize(rows):
    summary = {}
    for name in sorted({r["method"] for r in rows}):
        group = [r for r in rows if r["method"] == name]
        s = {
            k: float(np.mean([r[k] for r in group]))
            for k in group[0]
            if k not in ("method", "tx", "view")
        }
        s["views"] = len(group)
        for k in (
            "w",
            "two",
            "dft16",
            "dft_pred",
            "phase",
            "bits",
            "los",
            "mv_deg",
            "cb_deg",
            "mv_peak",
            "cb_peak",
        ):
            if k in s:
                vals = np.array([r[k] for r in group])
                s[k + "_p50"], s[k + "_p90"] = np.percentile(vals, [50, 90]).tolist()
                if k in ("w", "two", "dft16", "dft_pred", "phase", "bits", "los"):
                    s[k + "_above3"] = int(np.sum(vals > 3))
        summary[name] = s
    return summary


@torch.inference_mode()
def evaluate(args):
    global D
    D = args.device
    torch.set_num_threads(args.threads)
    root = args.data
    records = json.loads(
        (root / "index/frozen_queries.json").read_text(encoding="utf8")
    )
    with (root / "index/axes.csv").open(encoding="utf8", newline="") as src:
        table = {
            (int(r["tx_id"]), r["view"]): r
            for r in csv.DictReader(src)
            if r["split"] == "frozen"
        }
    if (
        len(records) != 768
        or len(table) != 768
        or set(table) != {(r["id"], r["v"]) for r in records}
    ):
        raise ValueError(
            "Expected 12 held-out TXs x 16 receiver positions x four headings"
        )
    if not 1 <= args.limit <= len(records):
        raise ValueError("Use a limit between 1 and 768")
    modes = ("iso", "panel") if args.variant == "both" else (args.variant,)
    if args.baselines:
        modes = modes + tuple(s + "_base" for s in modes)
    names = {
        "iso": "V22_energy",
        "panel": "P26_set_2",
        "iso_base": "V20_plain_12000",
        "panel_base": "WT8_point",
    }
    models = {k: build_model(root, k, D, args.geometry) for k in modes}
    metric = Metrics(args.lpips)
    save_images = bool(getattr(args, "save_images", False))
    opt_renderer = OpticalRenderer.from_data_dir(root, args.geometry) if save_images else None
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    previous = None
    start = time.monotonic()
    for j, r in enumerate(records[: args.limit], 1):
        i, v = r["id"], r["v"]
        if i != previous:
            tx = np.asarray(r["xyz"])
            panel = Panel(4, 4, "tr38901", r["yaw"])
            fields = {
                k: model.illuminate(tx, panel if k.startswith("panel") else Panel())
                for k, model in models.items()
            }
            previous = i
        if not np.allclose(tx, r["xyz"]) or panel.yaw != r["yaw"]:
            raise ValueError("TX definition changed within a group")
        rx, yaw = np.asarray(r["rx_m"], dtype=np.float32), r["rx_yaw_rad"]
        seed = 6418 + 10000 * i + int(v)
        weight = pilot(seed)
        links = {k: f.query(rx, yaw) for k, f in fields.items()}
        beams = {
            k: candidates(link, panel, tx, rx)
            for k, link in links.items()
            if k.startswith("panel")
        }
        rendered = {
            k: metric.renderer.render(link, weight if k in beams else None)
            for k, link in links.items()
        }
        # Only the scorer sees reference spectra, delay samples and true Gram matrices.
        with load_record(root, table[(i, v)]) as z:
            if not (
                str(z["group"]) == "frozen"
                and int(z["seed"]) == seed
                and int(z["stride"]) == 1
                and np.allclose(z["tx"], tx)
                and np.allclose(z["xyz"], rx)
                and np.isclose(z["angle"], yaw)
                and np.isclose(z["yaw"], panel.yaw)
            ):
                raise ValueError("Label metadata disagrees with query")
            tensor = lambda k: torch.as_tensor(z[k], device=D)
            if not torch.allclose(tensor("probe"), weight, rtol=1.0e-6, atol=1.0e-7):
                raise ValueError("Commanded beam mismatch")
            x, idx = tensor("x"), tensor("idx").long()
            pd = torch.zeros(256, device=D).index_add_(
                0, (idx // 5).clamp(max=255), x.abs().square().sum(0)
            )
            q = tensor("q1").cdouble()
            expected = (weight.cdouble().conj() @ q @ weight.cdouble()).real
            if abs(float(10.0 * (tensor("pd1").sum() / expected).log10())) >= 0.01:
                raise ValueError("Power disagreement")
            for k, image in rendered.items():
                h = "1" if k in beams else ""
                cb = torch.as_tensor(z["cb" + h].astype("float32") / 65535.0, device=D)
                db_truth = tensor("db" + h)
                pd_truth = tensor("pd1") if h else pd
                scores = metric.compare(
                    image,
                    cb,
                    db_truth,
                    pd_truth,
                    links[k].reference_db,
                    1,
                )
                if h:
                    scores.update(beam_stats(q, beams[k], links[k]))
                if save_images:
                    lo, hi = links[k].reference_db
                    gt_cb_rgb = metric.renderer.rgb(cb).cpu().numpy()
                    gt_mv_rgb = metric.renderer.rgb(((db_truth - lo) / (hi - lo)).clamp(0, 1)).cpu().numpy()
                    opt_rgb = opt_renderer.render(rx, yaw) if opt_renderer is not None else None
                    stem = f"{i}_{v}.png"
                    for op, pred_rgb, gt_rgb in (
                        ("CBF", image["cbf_rgb"].cpu().numpy(), gt_cb_rgb),
                        ("MVDR", image["mvdr_rgb"].cpu().numpy(), gt_mv_rgb),
                    ):
                        (args.output / k / op / "renders").mkdir(parents=True, exist_ok=True)
                        (args.output / k / op / "gt").mkdir(parents=True, exist_ok=True)
                        Image.fromarray(pred_rgb).save(args.output / k / op / "renders" / stem)
                        Image.fromarray(gt_rgb).save(args.output / k / op / "gt" / stem)
                    save_compare_row(
                        args.output / k / "compare" / stem,
                        view_id=f"{i}_{v}",
                        cb_gt=gt_cb_rgb,
                        cb_pred=image["cbf_rgb"].cpu().numpy(),
                        mv_gt=gt_mv_rgb,
                        mv_pred=image["mvdr_rgb"].cpu().numpy(),
                        optical=opt_rgb,
                        cb_psnr=scores["cb_rgb"],
                        mv_psnr=scores["mv_rgb"],
                        subtitle=names[k],
                    )
                    if h:
                        w_dir = args.output / k / "weights"
                        w_dir.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(
                            w_dir / f"{i}_{v}.npz",
                            w=beams[k]["w"].cpu().numpy(),
                            w_prime=beams[k]["runner"].cpu().numpy(),
                            phase=beams[k]["phase"].cpu().numpy(),
                            bits=beams[k]["bits"].cpu().numpy(),
                            dft_pred=beams[k]["dft_pred"].cpu().numpy(),
                            los=beams[k]["los"].cpu().numpy(),
                            uniform=beams[k]["uniform"].cpu().numpy(),
                            q_pred=links[k].gram().cpu().numpy(),
                            q_true=q.cpu().numpy(),
                            delay_power_pred=image["delay_power"].cpu().numpy(),
                            delay_power_gt=pd_truth.cpu().numpy(),
                        )
                if not np.isfinite(list(scores.values())).all():
                    raise FloatingPointError("Invalid score")
                rows.append(dict(tx=i, view=v, method=names[k], **scores))
        if j == 1 or j % 32 == 0:
            print(
                "Evaluated",
                j,
                "of",
                args.limit,
                "in",
                round(time.monotonic() - start, 2),
                "s",
                flush=True,
            )
    with (args.output / "per_link.csv").open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(
            fp, list(dict.fromkeys(key for row in rows for key in row))
        )
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        complete=args.limit == 768,
        views=args.limit,
        lpips=args.lpips,
        device=D,
        torch=str(torch.__version__),
        mean=summarize(rows),
    )
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print("Results", args.output / "summary.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Local field_v1 directory")
    p.add_argument(
        "--geometry", type=Path, help="Optional alternate optical representation"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--variant", choices=["iso", "panel", "both"], default="both")
    p.add_argument("--baselines", action="store_true", help="Also run V20 and/or WT8")
    p.add_argument(
        "--lpips",
        action="store_true",
        help="Fetch VGG feature weights if not already cached",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int, default=768)
    p.add_argument("--save-images", action="store_true")
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
