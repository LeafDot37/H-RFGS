# H-RFGS

**Reusable Complex-Channel Radiance Fields for Access Point Placement and Beam Selection**

[![Dataset on ModelScope](https://img.shields.io/badge/ModelScope-LeafDot37%2FH--RFGS-blue)](https://modelscope.cn/datasets/LeafDot37/H-RFGS)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

**English** | [简体中文](README_zh.md)

`H-RFGS` predicts complex receive delay responses $H_n \in \mathbb{C}^{M \times T}$ across unseen transmitter locations, panel yaws, and array excitations from a frozen optical 3D Gaussian reconstruction—without per-transmitter retraining. A zero-sum orthogonal projection ($I - J$) on active delay bins refines the receive covariance for Capon/MVDR imaging while strictly preserving normalized conventional beamforming (CBF) and the transmit-element Gram matrix $Q = A^{\mathsf{H}}A$.

<p align="center">
  <img src="docs/figures/application.png" alt="Moving transmitter task" width="96%"/>
</p>

## Architecture & Invariants

<p align="center">
  <img src="docs/figures/architecture.png" alt="H-RFGS pipeline" width="96%"/>
</p>

1. **Optical Support (once per scene)**: Pools frozen optical 3D Gaussians into oriented surface cells and candidate reflection planes.
2. **TX-Conditioned RF Field**: Predicts positive cell amplitudes $a_i(\mathbf{t})$ and complex array factors $f_{ni}$ before any receiver query.
3. **Orthogonal Covariance Refinement**: Solves a constrained Procrustes projection over the DFT + principal basis so MVDR angular imaging improves while CBF normalization and all transmit beam power rankings remain exact.

<p align="center">
  <img src="docs/figures/invariants.png" alt="Orthogonal covariance refinement invariants" width="96%"/>
</p>

## Key Results

| Protocol | Method / Setting | Target TX Train Views | Links / Views | CBF LPIPS ↓ | MVDR LPIPS ↓ | PSNR (CBF / MVDR, dB) ↑ | Beam / Placement Metric |
|---|---|---|---|---|---|---|---|
| Public fixed-TX | **H-RFGS** (zero-shot TX) | 0 | 640 | **0.327** | **0.335** | **15.44** / 15.24 | — |
| Public fixed-TX | RF-3DGS (released) | 2,560 | 640 | 0.446 | 0.391 | 14.13 / **16.02** | — |
| Unseen TX & RX (NIST Lobby) | H-RFGS, single isotropic | 0 | 768 | 0.255 | 0.149 | 17.70 / **21.49** | — |
| Unseen TX & RX (NIST Lobby) | H-RFGS, 4×4 panel | 0 | 768 | 0.279 | 0.269 | 17.16 / 16.91 | **85.8%** (0 probes) / **88.9%** (2 probes) retained power |
| Panel commands & yaw (0° / 60°) | H-RFGS, 4 beams × 2 yaws | 0 | 4,096 | 0.289 | 0.266 | 16.99 / 17.17 | — |
| Placement selection (4 candidates) | H-RFGS, 10 held-out routes | 0 | 320 | — | — | — | **1.09 dB** mean gain over staying (nearest-to-RX: 0.05 dB) |

<p align="center">
  <img src="docs/figures/spectra.png" alt="Public spectra comparison" width="96%"/>
</p>

<p align="center">
  <img src="docs/figures/decisions.png" alt="Transmit beam selection and placement" width="96%"/>
</p>

## Repository Layout

```text
H-RFGS/
├── src/hrfgs/               # Core field model, training pipeline, orthogonal projection, renderer & CLI
├── scripts/
│   ├── download_data.py     # Fetch & SHA-256 verify ModelScope dataset & models (LeafDot37/H-RFGS)
│   ├── prepare_gaussians.py # Build *.field.npz optical support from frozen 3DGS point_cloud.ply
│   ├── train.py             # Open multi-stage training pipeline starting from physical 3D Gaussians
│   ├── evaluate_all.py      # End-to-end evaluator saving {CBF,MVDR}/{gt,renders}, compare/ rows, w/w' & overviews
│   ├── reproduce_figures.py # Regenerate all 17 paper figures
│   └── figures/             # Individual figure scripts
├── tests/                   # Deterministic unit tests (invariance, PLY parsing & demo E2E)
├── examples/
│   ├── rf3dgs_public/       # Full 640-view RF-3DGS public test outputs ({CBF,MVDR}/{gt,renders}, compare/) & poses
│   ├── iso/                 # Public + all 68 unseen test TXs (frozen 12 + reserve 8 + sealed 4 + blind 4 + mobility 40) & summary.json
│   └── panel/               # All 12 unseen TXs (1200–1211) + 4 command TXs (912–915), weights/ (w/w') & summary.json
└── docs/figures/            # Showcase overview figures rendered above
```

## Quick Start & End-to-End Verification

### 1. Install
```bash
pip install -e .
pip install -r requirements.txt
```

### 2. Zero-Data Unit Tests & Synthetic End-to-End Smoke Run
Runs in ~10 seconds without downloading external files:
```bash
python -m unittest discover -s tests -v
python -m hrfgs.demo --output runs/demo
```
Expected checks:
- Orthogonal Procrustes / balanced projection invariance ($Q$ error $< 2\times 10^{-6}$, normalized CBF invariance)
- Standard 3DGS `point_cloud.ply` parsing, synthetic room training, optimal `w` / runner-up `w'` beam selection, and `{CBF,MVDR}/{gt,renders}/` + paired `compare/` row PNGs (`Optical + CBF Ref/Pred + MVDR Ref/Pred`) in `runs/demo/`.

### 3. Download Pretrained Models, Physical Gaussians & Benchmark Labels (ModelScope)
All pretrained checkpoints (`WT8_point.pt`, `V20_plain_12000.pt`, `V22_energy.pt`, `P19_joint.pt`, `P26_set_2.pt`, `lobby.field.npz`), raw physical 3D Gaussians (`physical_gaussians/point_cloud.ply`), test splits, and figure inputs are hosted on ModelScope:
👉 **[https://modelscope.cn/datasets/LeafDot37/H-RFGS](https://modelscope.cn/datasets/LeafDot37/H-RFGS)**

```bash
# Quick (~120 MB): trained models, indices, and figure numerical inputs
python scripts/download_data.py --subset quick --output data

# Evaluation (~2.2 GB): adds held-out test splits (frozen, commands, mobility)
python scripts/download_data.py --subset eval --output data

# Training (~4.8 GB): adds raw physical Gaussians (point_cloud.ply) + training labels
python scripts/download_data.py --subset train --output data

# Full (~7.7 GB): complete archive with SHA-256 verification
python scripts/download_data.py --subset full --output data
```

### 4. End-to-End Evaluation (All 5 Protocols) & Paper Figure Reproduction
```bash
# Evaluate all 5 protocols (demo, public 640-view, frozen iso/panel + w/w', commands, mobility),
# save {CBF,MVDR}/{gt,renders}/ + paired compare/ rows + beam weights, and generate per-task overview figures:
python scripts/evaluate_all.py --data-dir data --split all --output outputs/eval

# Regenerate all 17 paper figures separately (overlaying fresh evaluation results):
python scripts/reproduce_figures.py --data-dir data --eval-dir outputs/eval --output outputs/figures
```
`public` uses `examples/rf3dgs_public/` automatically when `--rf3dgs-dir` is omitted; pass `--rf3dgs-dir /path/to/RF-3DGS_dataset` and `--lpips` to evaluate against an external dataset checkout.

### 5. Retrain from Frozen Physical 3D Gaussians (`point_cloud.ply`)
```bash
# Stage 0 only: convert raw 3DGS point_cloud.ply -> lobby.field.npz
python scripts/prepare_gaussians.py --geometry data/physical_gaussians/point_cloud.ply --output outputs/retrain/lobby.field.npz

# Full multi-stage training (support -> base -> iso_filter -> iso_energy -> panel) + forward check
python scripts/train.py --data-dir data --geometry data/physical_gaussians/point_cloud.ply --output outputs/retrain --evaluate-after
```

## Single-Link CLI Usage
```bash
python -m hrfgs query \
  --geometry data/field_v1/models/lobby.field.npz \
  --weights data/field_v1/models/WT8_point.pt \
  --filter data/field_v1/models/P26_set_2.pt \
  --calibration data/field_v1/models/P19_joint.pt \
  --projection balanced \
  --panel 4 4 --pattern tr38901 --tx-yaw 35 \
  --tx 6.9 0.0 0.3 --rx 1.5 -3.0 0.2 --rx-yaw 90 \
  --output runs/link_query
```

## License
Code is released under the [Apache 2.0 License](LICENSE). Underlying third-party scene assets follow their respective licenses.
