"""Array and display operators used by the field and the benchmark.

Angles are in radians. The two scans intentionally use different manifolds.
The jet display interpolates the 256 entries after scalar normalization.
"""

from __future__ import annotations
import numpy as np
import torch

ANGLES = (-np.pi / 2, 0.0, np.pi / 2, np.pi)


def compute_angle_matrices(width: int = 300, height: int = 200, fov: float = 90.0):
    focal = width / (2 * np.tan(np.deg2rad(fov) / 2))
    x = np.linspace(-width / 2, width / 2, width)
    y = np.linspace(height / 2, -height / 2, height)
    xx, yy = np.meshgrid(x, y)
    d = np.stack([xx / focal, yy / focal, np.ones_like(xx)], -1)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    phi = np.arctan2(-d[..., 0], d[..., 2])
    theta = np.pi / 2 - np.arcsin(d[..., 1])
    return (theta.astype(np.float32), phi.astype(np.float32))


def _element_grid(M: int):
    values = 0.25 + 0.5 * np.arange(M / 2)
    y_i = np.concatenate((-values[::-1], values))
    z_i = np.concatenate((values[::-1], -values))
    y_i_grid, z_i_grid = np.meshgrid(y_i, z_i)
    y = np.reshape(y_i_grid.transpose(), M**2)
    z = np.reshape(z_i_grid.transpose(), M**2)
    return (y.astype(np.float32), z.astype(np.float32))


def steering_vector(M: int, theta_grid: np.ndarray, phi_grid: np.ndarray) -> np.ndarray:
    y, z = _element_grid(M)
    v = np.sin(theta_grid) * np.sin(phi_grid)
    w = np.cos(theta_grid)
    phase = 2 * np.pi * (y[:, None, None] * v[None] + z[:, None, None] * w[None])
    return np.exp(1j * phase).astype(np.complex64)


def tr38901_gain(theta_grid: np.ndarray, phi_grid: np.ndarray) -> np.ndarray:
    t3db = np.deg2rad(65.0)
    a_max = 30.0
    g_e_max = 8.0
    phi = np.asarray(phi_grid, np.float64)
    phi = phi + np.pi
    phi = phi - np.floor(phi / (2 * np.pi)) * 2 * np.pi
    phi = phi - np.pi
    a_v = -np.minimum(
        12.0 * ((np.asarray(theta_grid, np.float64) - np.pi / 2) / t3db) ** 2, a_max
    )
    a_h = -np.minimum(12.0 * (phi / t3db) ** 2, a_max)
    a_db = -np.minimum(-(a_v + a_h), a_max) + g_e_max
    return np.sqrt(10.0 ** (a_db / 10.0)).astype(np.float32)


def array_manifold_vector(
    M: int, theta_grid: np.ndarray, phi_grid: np.ndarray
) -> np.ndarray:
    y, z = _element_grid(M)
    v = np.sin(theta_grid) * np.sin(phi_grid)
    w = np.cos(theta_grid)
    phase = 2 * np.pi * (y[:, None, None] * v[None] + z[:, None, None] * w[None])
    gain = tr38901_gain(theta_grid, phi_grid)[None]
    return (gain * np.exp(1j * phase)).astype(np.complex64)


def read_colmap_poses(data_root) -> dict:
    import os

    out = {}
    path = os.path.join(str(data_root), "sparse", "0", "images.txt")
    for line in open(path, encoding="utf-8"):
        f = line.split()
        if len(f) < 10:
            continue
        i = int(f[0])
        w, x, y, z = (float(v) for v in f[1:5])
        t = np.array([float(v) for v in f[5:8]], np.float64)
        R = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        out[i] = ((-R.T @ t).astype(np.float32), ANGLES[(i - 1) % 4])
    return out


V_SPACING = 0.5

H_SPACING = 0.5


def element_positions(nr: int, nc: int):
    ys = (np.arange(nr) - (nr - 1) / 2.0) * V_SPACING
    zs = ((nc - 1) / 2.0 - np.arange(nc)) * H_SPACING
    Y, Z = np.meshgrid(ys, zs, indexing="ij")
    return (Y.ravel().astype(np.float64), Z.ravel().astype(np.float64))


_JET_SEG = {
    "red": [(0.0, 0.0), (0.35, 0.0), (0.66, 1.0), (0.89, 1.0), (1.0, 0.5)],
    "green": [
        (0.0, 0.0),
        (0.125, 0.0),
        (0.375, 1.0),
        (0.64, 1.0),
        (0.91, 0.0),
        (1.0, 0.0),
    ],
    "blue": [(0.0, 0.5), (0.11, 1.0), (0.34, 1.0), (0.65, 0.0), (1.0, 0.0)],
}


def make_jet_lut(n: int = 256) -> torch.Tensor:
    u = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    cols = []
    for key in ("red", "green", "blue"):
        pts = _JET_SEG[key]
        xs = torch.tensor([p[0] for p in pts], dtype=torch.float64)
        ys = torch.tensor([p[1] for p in pts], dtype=torch.float64)
        idx = torch.searchsorted(xs, u, right=True).clamp(1, xs.numel() - 1)
        x0, x1 = (xs[idx - 1], xs[idx])
        y0, y1 = (ys[idx - 1], ys[idx])
        w = (u - x0) / (x1 - x0)
        cols.append((y0 + w * (y1 - y0)).clamp(0.0, 1.0))
    return torch.stack(cols, dim=-1).to(torch.float32)


def apply_jet(u01: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    if u01.dim() == 2:
        u01 = u01.unsqueeze(0)
    if u01.dim() != 3:
        raise ValueError(f"apply_jet 期望 (H,W) 或 (1,H,W)，收到 {tuple(u01.shape)}")
    if u01.shape[0] != 1:
        raise ValueError(
            f"apply_jet 只接受单通道标量图，收到 {u01.shape[0]} 通道 {tuple(u01.shape)}。多频段必须先 combine_bands() 合成成单一标量再查表；直接传多通道会静默丢弃通道 1+（旧版行为，已封死）。"
        )
    u = u01
    n = lut.shape[0]
    x = torch.clamp(u, 0.0, 1.0) * (n - 1)
    i0 = x.detach().floor().long().clamp(0, n - 2)
    frac = x - i0.to(x.dtype)
    c0 = lut[i0]
    c1 = lut[i0 + 1]
    col = c0 + frac.unsqueeze(-1) * (c1 - c0)
    return col[0].permute(2, 0, 1).contiguous()
