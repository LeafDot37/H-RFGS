# H-RFGS

**Reusable Complex-Channel Radiance Fields for Access Point Placement and Beam Selection**

[![Dataset on ModelScope](https://img.shields.io/badge/ModelScope-LeafDot37%2FH--RFGS-blue)](https://modelscope.cn/datasets/LeafDot37/H-RFGS)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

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

| Protocol | Setting / Split | Links / Views | CBF PSNR (dB) | MVDR PSNR (dB) | Beam Retained Power |
|---|---|---|---|---|---|
| Public fixed-TX (zero-shot TX) | Single antenna vs. RF-3DGS | 640 | **15.44** (+1.31) | 15.24 (−0.78, LPIPS −0.056) | — |
| Unseen TX & RX (NIST Lobby) | Single isotropic antenna | 768 | 17.70 | **21.49** | — |
| Unseen TX & RX (NIST Lobby) | 4×4 panel (0 / 2 probes) | 768 | 17.16 | 16.91 | **85.8% / 88.9%** |
| Panel commands & yaw (0° / +60°) | 4 beams × 2 yaws | 4,096 | 16.99 | 17.17 | — |
| Placement selection (4 candidates) | 10 held-out routes | 320 | — | — | **+1.09 dB** mean gain over staying |

<p align="center">
  <img src="docs/figures/spectra.png" alt="Public spectra comparison" width="96%"/>
</p>

<p align="center">
  <img src="docs/figures/decisions.png" alt="Transmit beam selection and placement" width="96%"/>
</p>

## Repository Layout

```text
H-RFGS/
├── src/hrfgs/          # Core field model, orthogonal projection, spectrum renderer & CLI
├── scripts/
│   ├── download_data.py     # Fetch & SHA-256 verify ModelScope dataset (LeafDot37/H-RFGS)
│   ├── evaluate_all.py      # End-to-end evaluator (demo, frozen, commands, mobility, public)
│   ├── reproduce_figures.py # Regenerate all quantitative and schematic figures
│   └── figures/             # Individual figure scripts
├── tests/                   # Deterministic unit tests (orthogonal invariance & demo E2E)
├── examples/                # Pre-generated sample outputs (iso & panel)
└── docs/figures/            # Showcase images rendered above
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
- Synthetic box training, optimal beam selection, delay energy conservation, and CBF/MVDR PNG generation in `runs/demo/`.

### 3. Download Benchmark Data & Models (ModelScope)
All pre-trained checkpoints, frozen test labels, split indices, and figure numerical archives are hosted on ModelScope:
👉 **[https://modelscope.cn/datasets/LeafDot37/H-RFGS](https://modelscope.cn/datasets/LeafDot37/H-RFGS)**

```bash
# Quick (~120 MB): trained models, indices, and figure numerical inputs
python scripts/download_data.py --subset quick --output data

# Evaluation (~2.2 GB): adds held-out test splits (frozen, commands, mobility)
python scripts/download_data.py --subset eval --output data

# Full (~11.2 GB): complete field_v1 archive with SHA-256 verification
python scripts/download_data.py --subset full --output data
```

### 4. End-to-End Evaluation & Paper Figure Reproduction
```bash
# Run held-out evaluations against the downloaded ModelScope dataset
python scripts/evaluate_all.py --data-dir data --split demo frozen commands mobility --output outputs/eval

# Regenerate all figures (overlaying fresh evaluation results when complete splits are present)
python scripts/reproduce_figures.py --data-dir data --eval-dir outputs/eval --output outputs/figures
```
To additionally run the 640-view public RGB benchmark against the external `RF-3DGS_dataset`:
```bash
python scripts/evaluate_all.py --data-dir data --rf3dgs-dir /path/to/RF-3DGS_dataset --split public --lpips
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
