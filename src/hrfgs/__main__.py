"""Run one position query. Only geometry, coordinates, array options and trained weights enter the forward pass."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .field import FieldModel, Panel
from .geometry import optical_input
from .render import SpectrumRenderer


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m hrfgs")
    p = parser.add_subparsers(dest="action", required=True)
    q = p.add_parser("query", help="Compute complex channels, beam weights and two spectra")
    q.add_argument("--geometry", type=Path, required=True)
    q.add_argument("--weights", type=Path, required=True)
    q.add_argument("--filter", type=Path)
    q.add_argument("--calibration", type=Path, help="Optional 4x4 zero-sum path gains")
    q.add_argument("--coherent", type=Path, help="Optional 1x1 delay-axis rotation")
    q.add_argument("--energy", type=Path, help="1x1 power and time-of-arrival correction")
    q.add_argument("--energy-mode", choices=["both", "delay", "dominant"], default="both")
    q.add_argument(
        "--projection", choices=["coherent", "block", "tap", "exact", "linear", "power", "balanced"]
    )
    q.add_argument("--tx", nargs=3, type=float, metavar=("X", "Y", "Z"), required=True)
    q.add_argument("--rx", nargs=3, type=float, metavar=("X", "Y", "Z"), required=True)
    q.add_argument("--tx-yaw", type=float, default=0.0, help="Degrees from the positive x axis")
    q.add_argument("--rx-yaw", type=float, required=True, help="Degrees from the positive x axis")
    q.add_argument("--panel", nargs=2, type=int, default=[1, 1], metavar=("ROWS", "COLS"))
    q.add_argument("--pattern", choices=["iso", "tr38901"], default="iso")
    q.add_argument("--beam", choices=["optimal", "phase", "uniform"], default="optimal")
    source = q.add_mutually_exclusive_group()
    source.add_argument(
        "--weights-npy", type=Path, help="An explicit complex TX vector in .npy format"
    )
    source.add_argument(
        "--probe-db",
        type=float,
        nargs=2,
        metavar=("FIRST", "SECOND"),
        help="Measured powers for the two exported candidate beams",
    )
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    q.add_argument("--mvdr-engine", choices=["direct", "lag"], default="direct")
    q.add_argument(
        "--loading",
        choices=["learned", "fixed", "strict"],
        default="learned",
        help="Use the trained relative loading, a fixed 1e-6, or a checked unregularized solve",
    )
    q.add_argument("--threads", type=int, default=4)
    q.add_argument("--output", type=Path, required=True)
    g = p.add_parser(
        "export", help="Extract the three optical arrays from a visual 3DGS checkpoint"
    )
    g.add_argument("--geometry", type=Path, required=True)
    g.add_argument("--output", type=Path, required=True)
    return parser


def query(a):
    torch.set_num_threads(a.threads)
    model = FieldModel(
        a.geometry,
        a.weights,
        a.filter,
        a.projection,
        a.device,
        calibration=a.calibration,
        coherent=a.coherent,
        energy=a.energy,
        energy_mode=a.energy_mode,
    )
    panel = Panel(*a.panel, pattern=a.pattern, yaw=math.radians(a.tx_yaw))
    tx = model.illuminate(a.tx, panel)
    link = tx.query(a.rx, math.radians(a.rx_yaw))
    opt = link.optimal()
    if a.probe_db is not None:
        if a.beam != "optimal":
            raise ValueError("Use the two unrestricted probe beams with --probe-db")
        weights = link.choose_probe(a.probe_db)
    elif a.weights_npy is not None:
        weights = torch.as_tensor(
            np.load(a.weights_npy, allow_pickle=False), device=model.device, dtype=torch.complex64
        )
        if (
            tuple(weights.shape) != (panel.size,)
            or not torch.isfinite(weights).all()
            or weights.norm() == 0
        ):
            raise ValueError("Expected a nonzero finite TX vector matching the panel size")
        weights = weights / weights.norm()
    elif a.beam == "uniform":
        weights = torch.ones_like(opt) / math.sqrt(panel.size)
    elif a.beam == "phase":
        weights = link.optimal(phase_only=True)
    else:
        weights = opt
    renderer = SpectrumRenderer(a.device, engine=a.mvdr_engine, loading=a.loading)
    y = renderer.render(link, weights)
    y.update(renderer.delay_maps(y["h"]))
    if not torch.isfinite(y["mvdr_db"]).all():
        raise FloatingPointError("Nonfinite MVDR output")
    result = dict(
        y,
        basis=link.basis,
        Q=link.gram(),
        w=weights,
        w_prime=opt,
        probe_beams=link.probes(min(2, panel.size)),
        w_phase=link.optimal(True),
        los_gate=link.los_gate,
        reflection=link.reflection,
        delay_ns=link.path_delay_ns,
        echo=link.echo,
        calibration_gain=link.gain,
        loading=renderer.relative_loading(link, weights),
        model_loading=link.loading_for(weights),
    )
    if link.rotation_cosine is not None:
        result["rotation_cosine"] = link.rotation_cosine
    if link.path_gains is not None:
        result["path_gains"] = link.path_gains
    if link.loading_q is not None:
        result["loading_q"] = link.loading_q
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / "response.npz", **{k: v.detach().cpu().numpy() for k, v in result.items()}
    )
    for m in ["cbf", "mvdr"]:
        Image.fromarray(y[m + "_rgb"].cpu().numpy()).save(out / (m + ".png"))
    colors = renderer.rgb(y["delay_peak_ns"] / 128.0)
    colors[~y["delay_valid"]] = 0
    Image.fromarray(colors.cpu().numpy()).save(out / "delay_peak.png")
    report = dict(
        tx_m=a.tx,
        rx_m=a.rx,
        tx_yaw_degrees=a.tx_yaw,
        rx_yaw_degrees=a.rx_yaw,
        tx_panel=a.panel,
        tx_pattern=a.pattern,
        rx_panel=[10, 10],
        frequency_hz=2.4e9,
        tap_ns=0.5,
        delay_image="Power peak per steering direction, bin centre in ns, jet [0,128], invalid pixels black",
        num_taps=256,
        field=model.name,
        correction=model.correction,
        calibration=a.calibration.stem if a.calibration else None,
        coherent=a.coherent.stem if a.coherent else None,
        energy=a.energy.stem if a.energy else None,
        energy_mode=a.energy_mode if a.energy else None,
        projection=model.projection,
        beam="feedback" if a.probe_db is not None else "file" if a.weights_npy else a.beam,
        probe_reports_db=a.probe_db,
        selected_probe=int(np.argmax(a.probe_db)) if a.probe_db is not None else None,
        model_reference_db=link.reference_db,
        mvdr_engine=a.mvdr_engine,
        loading_mode=a.loading,
        loading=float(renderer.relative_loading(link, weights)),
        model_loading=float(link.loading_for(weights)),
        los_gate=float(link.los_gate),
        predicted_energy=float(y["delay_power"].sum()),
        predicted_optimal_energy=float(link.response(opt).abs().square().sum()),
        active_surface_count=len(model.scene.xyz),
    )
    (out / "query.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    a = build_parser().parse_args()
    if a.action == "export":
        x = optical_input(a.geometry)
        a.output.parent.mkdir(exist_ok=True, parents=True)
        with a.output.open("wb") as f:
            np.savez_compressed(f, **x)
        print("Saved", len(x["x"]), "optical Gaussians to", a.output)
    else:
        query(a)


if __name__ == "__main__":
    main()
