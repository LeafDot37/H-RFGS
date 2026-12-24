"""A self-contained end-to-end check with a generated box and simulated links.

This fixture is independent of the study and has no pretrained weights. Its
six ideal specular walls, small fit and fixed loading are for testing only.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import FieldModel, Panel, SpectrumRenderer, TransmitterField
from .compare import save_compare_row
from .heads import TransportHead
from .optical import render_box_optical


def room(path):
    """Make the three optical arrays consumed by the normal scene loader."""
    limits = np.array([3.1, 2.3, 1.5])
    xyz, normals = [], []
    for axis in range(3):
        for sign in (-1, 1):
            spans = [
                np.array([b * sign]) if axis == i else np.linspace(-b, b, 23)
                for i, b in enumerate(limits)
            ]
            points = np.stack(np.meshgrid(*spans, indexing="ij"), -1).reshape(-1, 3)
            xyz.append(points)
            normals.append(np.tile(-sign * np.eye(3)[axis], (len(points), 1)))
    x = np.vstack(xyz).astype("float32")
    np.savez_compressed(
        path, x=x, alpha=np.full(len(x), 0.9, dtype="float32"),
        normal=np.vstack(normals).astype("float32"),
    )


@torch.no_grad()
def reference(scene, tx, rx, yaw):
    d = scene.paths(tx, rx, yaw)
    gain = torch.cat([d["path"].real.new_ones(1), -0.48 * d["valid"].float()])
    taps = (d["time"] * 2).long().clamp(0, 255)
    h = d["path"].new_zeros((100, 256))
    h.index_add_(1, taps, (gain[:, None] * d["path"]).T)
    return h


def checkpoint(head, path):
    torch.save({
        "config": {"name": "toy", "mode": "amplitude", "scene": "clean"},
        "base": "synthetic-room", "state": head.state_dict(), "ref": (-115., -42.),
    }, path)


def miniature_fit(geometry, path, steps):
    checkpoint(TransportHead("amplitude"), path)
    model = FieldModel(geometry, path)
    train = [([-1.2, 0.0, 0.35], [1.3, 0.4, -0.25], math.pi),
             ([-1.0, 0.7, 0.12], [0.3, -0.5, -0.3], 2.5)]
    labels = [reference(model.scene, *coords) for coords in train]
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=0.003)
    losses = []
    model.head.train()
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = 0.0
        for (tx, rx, yaw), label in zip(train, labels):
            field = TransmitterField(model, tx, Panel())
            pred = field._propagate(model.receiver(rx, yaw)).basis[0]
            loss = loss + (pred - label).abs().square().sum() / label.abs().square().sum()
        loss = loss / len(train)
        losses.append(float(loss.detach()))
        if step == steps:
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    checkpoint(model.head, path)
    return losses


@torch.no_grad()
def example(model, dest, panel, name, renderer):
    rx = model.receiver([1.45, -0.2, -0.15], math.pi)
    candidates = [[-1.8, -1.3, 0.2], [-1.6, 0.9, 0.45]]
    fields = (model.illuminate(t, panel) for t in candidates)
    chosen = rx.recommend(fields)
    link = chosen.link
    w = chosen.weights
    scan = renderer.render(link, w)
    delay = renderer.delay_maps(scan["h"])
    q = link.gram()
    eig = torch.linalg.eigvalsh(q)[-1]
    if not torch.allclose(scan["delay_power"].sum().double(), eig, rtol=2e-5, atol=1e-13):
        raise ArithmeticError("Beam power and delay-integrated energy disagree")
    if not torch.isfinite(scan["mvdr_db"]).all():
        raise ArithmeticError("Nonfinite MVDR response")
    out = dest / name
    for op, key in (("CBF", "cbf_rgb"), ("MVDR", "mvdr_rgb")):
        (out / op / "renders").mkdir(parents=True, exist_ok=True)
        (out / op / "gt").mkdir(parents=True, exist_ok=True)
        Image.fromarray(scan[key].cpu().numpy()).save(out / op / "renders" / "00001.png")
    # Save analytical single-antenna box reference in matching gt/ folders
    ref_h = reference(model.scene, chosen.tx, [1.45, -0.2, -0.15], math.pi)
    ref_scan = renderer.render(
        type(link)(
            basis=ref_h[None], loading=link.loading, reference_db=link.reference_db,
            los_gate=link.los_gate, path_delay_ns=link.path_delay_ns,
            reflection=link.reflection, echo=link.echo, gain=link.gain,
        )
    )
    for op, key in (("CBF", "cbf_rgb"), ("MVDR", "mvdr_rgb")):
        Image.fromarray(ref_scan[key].cpu().numpy()).save(out / op / "gt" / "00001.png")
    opt_rgb = render_box_optical((3.1, 2.3, 1.5), [1.45, -0.2, -0.15], math.pi)
    save_compare_row(
        out / "compare" / "00001.png",
        view_id="00001",
        cb_gt=ref_scan["cbf_rgb"].cpu().numpy(),
        cb_pred=scan["cbf_rgb"].cpu().numpy(),
        mv_gt=ref_scan["mvdr_rgb"].cpu().numpy(),
        mv_pred=scan["mvdr_rgb"].cpu().numpy(),
        optical=opt_rgb,
        subtitle=name,
    )
    for k in ("cbf", "mvdr"):
        Image.fromarray(scan[k + "_rgb"].cpu().numpy()).save(out / (k + ".png"))
    colors = renderer.rgb(delay["delay_peak_ns"] / 128.)
    colors[~delay["delay_valid"]] = 0
    Image.fromarray(colors.cpu().numpy()).save(out / "delay_peak.png")
    probes = link.probes(min(2, panel.size))
    w_prime = probes[1] if len(probes) > 1 else w
    tensors = dict(
        **scan, **delay, basis=link.basis, w=w, w_prime=w_prime, Q=q,
        w_phase=link.optimal(phase_only=True),
        probe_beams=probes,
    )
    np.savez_compressed(out / "response.npz", **{k: t.cpu().numpy() for k, t in tensors.items()})
    return dict(
        tx_candidates_m=candidates, selected=chosen.index, predicted_powers=chosen.powers.tolist(),
        basis_shape=list(link.basis.shape), relative_beam_energy_error=float(
            (scan["delay_power"].sum().double() - eig).abs() / eig
        ),
    )


def run(output, steps=8):
    if steps < 1:
        raise ValueError("Choose at least one training step")
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    paths = [output / "room.npz", output / "toy.pt"]
    if any(p.exists() for p in paths) or any((output/n).exists() for n in ("iso", "panel", "report.json")):
        raise FileExistsError("Use a new output directory to preserve previous results")
    torch.manual_seed(1700)
    room(paths[0])
    losses = miniature_fit(*paths, steps)
    model = FieldModel(*paths)
    renderer = SpectrumRenderer("cpu", loading="fixed")
    report = dict(
        purpose="Generated test fixture. No benchmark observations or pretrained parameters.",
        training_nmse=losses, steps=steps,
        iso=example(model, output, Panel(), "iso", renderer),
        panel=example(model, output, Panel(4, 4, "tr38901"), "panel", renderer),
    )
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/demo"))
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    print(json.dumps(run(a.output, a.steps), indent=2))


if __name__ == "__main__":
    main()
