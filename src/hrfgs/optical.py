"""Optical receiver-view rendering for H-RFGS comparison rows."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import torch


def _box_intersection(origin: np.ndarray, dirs: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Render a clean ray-cast optical view of the six-wall synthetic box room."""
    h, w, _ = dirs.shape
    d = dirs.reshape(-1, 3)
    best_t = np.full(d.shape[0], np.inf, dtype=np.float64)
    best_axis = np.zeros(d.shape[0], dtype=np.int32)
    best_sign = np.ones(d.shape[0], dtype=np.float64)

    for axis in range(3):
        for sign in (-1.0, 1.0):
            denom = d[:, axis]
            valid = denom != 0.0
            t = np.full(d.shape[0], np.inf, dtype=np.float64)
            t[valid] = (sign * limits[axis] - origin[axis]) / denom[valid]
            hit = t > 1.0e-3
            if not hit.any():
                continue
            pts = origin[None, :] + t[:, None] * d
            other = [a for a in range(3) if a != axis]
            inside = (
                hit
                & (np.abs(pts[:, other[0]]) <= limits[other[0]] + 1.0e-5)
                & (np.abs(pts[:, other[1]]) <= limits[other[1]] + 1.0e-5)
                & (t < best_t)
            )
            best_t[inside] = t[inside]
            best_axis[inside] = axis
            best_sign[inside] = sign

    pts = origin[None, :] + best_t[:, None] * d
    # Light-warm indoor wall palette with subtle meter-grid paneling
    palette = np.array(
        [
            [205, 198, 175],  # x walls
            [188, 196, 184],  # y walls
            [225, 222, 214],  # ceiling / floor
        ],
        dtype=np.float64,
    )
    rgb = palette[best_axis].copy()
    floor = (best_axis == 2) & (best_sign < 0)
    rgb[floor] = np.array([218, 212, 196], dtype=np.float64)

    u = np.where(best_axis == 0, pts[:, 1], pts[:, 0])
    v = np.where(best_axis == 2, pts[:, 1], pts[:, 2])
    grid = (np.abs(np.mod(u + 0.02, 0.75) - 0.02) < 0.02) | (
        np.abs(np.mod(v + 0.02, 0.75) - 0.02) < 0.02
    )
    rgb[grid] *= 0.86
    band = (best_axis < 2) & (np.abs(pts[:, 2] + 0.1) < 0.22)
    rgb[band] = np.array([92, 92, 86], dtype=np.float64)

    shade = np.clip(1.0 - 0.045 * best_t, 0.45, 1.0)[:, None]
    out = np.clip(rgb * shade, 0.0, 255.0).astype(np.uint8)
    return out.reshape(h, w, 3)


def render_box_optical(
    limits: tuple[float, float, float] | np.ndarray,
    rx_xyz: np.ndarray | list[float],
    rx_yaw_rad: float,
    width: int = 300,
    height: int = 200,
) -> np.ndarray:
    """Render synthetic room wall perspective from RX pose matching COLMAP pinhole intrinsics."""
    lim = np.asarray(limits, dtype=np.float64)
    origin = np.asarray(rx_xyz, dtype=np.float64)
    eta = float(rx_yaw_rad)
    # Camera axes in world coordinates matching COLMAP (fx=fy=width/2, 90 deg horizontal FOV)
    r_right = np.array([math.sin(eta), -math.cos(eta), 0.0], dtype=np.float64)
    r_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    r_fwd = np.array([math.cos(eta), math.sin(eta), 0.0], dtype=np.float64)

    fx = fy = width / 2.0
    cx, cy = width / 2.0, height / 2.0
    xs = (np.arange(width, dtype=np.float64) + 0.5 - cx) / fx
    ys = (np.arange(height, dtype=np.float64) + 0.5 - cy) / fy
    gx, gy = np.meshgrid(xs, ys)
    dirs = gx[..., None] * r_right + gy[..., None] * r_down + r_fwd
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True).clip(min=1.0e-8)
    return _box_intersection(origin, dirs, lim)


def _camera_matrix(rx_xyz: np.ndarray, rx_yaw_rad: float) -> tuple[np.ndarray, np.ndarray]:
    eta = float(rx_yaw_rad)
    r = np.array(
        [
            [math.sin(eta), -math.cos(eta), 0.0],
            [0.0, 0.0, -1.0],
            [math.cos(eta), math.sin(eta), 0.0],
        ],
        dtype=np.float32,
    )
    t = -r @ np.asarray(rx_xyz, dtype=np.float32)
    return r, t


def _load_ply_sh0(ply_path: Path, opacity_min: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with ply_path.open("rb") as f:
        props: list[str] = []
        n = 0
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("element vertex "):
                n = int(line.split()[-1])
            elif line.startswith("property float "):
                props.append(line.split()[-1])
            elif line == "end_header":
                break
        arr = np.fromfile(f, dtype="<f4", count=n * len(props)).reshape(n, len(props))
    idx = {name: i for i, name in enumerate(props)}
    xyz = arr[:, [idx["x"], idx["y"], idx["z"]]]
    opa = 1.0 / (1.0 + np.exp(-np.clip(arr[:, idx["opacity"]], -20.0, 20.0)))
    keep = opa >= opacity_min
    xyz = np.ascontiguousarray(xyz[keep], dtype=np.float32)
    if "f_dc_0" in idx:
        fdc = arr[keep][:, [idx["f_dc_0"], idx["f_dc_1"], idx["f_dc_2"]]]
        c0 = 0.28209479177387814
        rgb = np.clip(0.5 + c0 * fdc, 0.0, 1.0)
    else:
        rgb = np.full((len(xyz), 3), 0.75, dtype=np.float32)
    return xyz, np.ascontiguousarray((rgb * 255.0).round(), dtype=np.uint8), np.ascontiguousarray(opa[keep], dtype=np.float32)


class OpticalRenderer:
    """Renders 300x200 receiver optical views from 3DGS PLY, field support, or cached images."""

    def __init__(
        self,
        ply_path: Path | None = None,
        geometry_path: Path | None = None,
        width: int = 300,
        height: int = 200,
    ):
        self.width = int(width)
        self.height = int(height)
        self._cache: dict[tuple[float, float, float, float], np.ndarray] = {}
        self._mode = "none"
        self._xyz: np.ndarray | None = None
        self._rgb: np.ndarray | None = None
        self._normals: np.ndarray | None = None
        self._gs = None

        if ply_path is not None and Path(ply_path).is_file():
            ply = Path(ply_path)
            if torch.cuda.is_available():
                try:
                    self._init_cuda_gs(ply)
                    return
                except Exception:
                    pass
            self._xyz, self._rgb, _ = _load_ply_sh0(ply)
            self._mode = "ply_cpu"
            return

        if geometry_path is not None and Path(geometry_path).is_file():
            with np.load(geometry_path, allow_pickle=False) as z:
                self._xyz = np.asarray(z["surface_center"], dtype=np.float32)
                self._normals = np.asarray(z["surface_normal"], dtype=np.float32)
            # Subtle warm indoor shading from surface normals when raw PLY is not present
            base = np.array([196.0, 190.0, 174.0], dtype=np.float32)
            tint = 28.0 * self._normals
            self._rgb = np.clip(base[None, :] + tint, 40.0, 245.0).astype(np.uint8)
            self._mode = "support_cpu"

    def _init_cuda_gs(self, ply_path: Path) -> None:
        from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

        with ply_path.open("rb") as f:
            props: list[str] = []
            n = 0
            while True:
                line = f.readline().decode("ascii", errors="ignore").strip()
                if line.startswith("element vertex "):
                    n = int(line.split()[-1])
                elif line.startswith("property float "):
                    props.append(line.split()[-1])
                elif line == "end_header":
                    break
            arr = np.fromfile(f, dtype="<f4", count=n * len(props)).reshape(n, len(props))
        idx = {name: i for i, name in enumerate(props)}
        xyz = torch.from_numpy(arr[:, [idx["x"], idx["y"], idx["z"]]].copy()).cuda()
        opa = torch.sigmoid(torch.from_numpy(arr[:, [idx["opacity"]]].copy()).cuda())
        scales = torch.exp(torch.from_numpy(arr[:, [idx["scale_0"], idx["scale_1"], idx["scale_2"]]].copy()).cuda())
        rots = torch.nn.functional.normalize(
            torch.from_numpy(arr[:, [idx["rot_0"], idx["rot_1"], idx["rot_2"], idx["rot_3"]]].copy()).cuda(),
            dim=-1,
        )
        fdc = torch.from_numpy(arr[:, [idx["f_dc_0"], idx["f_dc_1"], idx["f_dc_2"]]].copy()).cuda()[:, None, :]
        frest = (
            torch.from_numpy(arr[:, [idx[f"f_rest_{k}"] for k in range(45)]].copy())
            .cuda()
            .view(n, 3, 15)
            .transpose(1, 2)
            .contiguous()
        )
        shs = torch.cat([fdc, frest], dim=1)
        znear, zfar = 0.01, 100.0
        thx, thy = 1.0, float(self.height) / float(self.width)
        pmat = torch.zeros(4, 4, device="cuda")
        pmat[0, 0] = 1.0 / thx
        pmat[1, 1] = 1.0 / thy
        pmat[2, 2] = zfar / (zfar - znear)
        pmat[2, 3] = -(zfar * znear) / (zfar - znear)
        pmat[3, 2] = 1.0
        self._gs = (xyz, opa, scales, rots, shs, pmat, GaussianRasterizationSettings, GaussianRasterizer)
        self._mode = "cuda_gs"

    @classmethod
    def from_data_dir(
        cls,
        data_dir: Path | None = None,
        geometry_path: Path | None = None,
    ) -> "OpticalRenderer":
        ply = None
        if data_dir is not None:
            root = Path(data_dir)
            for candidate in (
                root / "physical_gaussians" / "point_cloud.ply",
                root.parent / "physical_gaussians" / "point_cloud.ply",
                root / "point_cloud.ply",
            ):
                if candidate.is_file():
                    ply = candidate
                    break
        if geometry_path is None and data_dir is not None:
            root = Path(data_dir)
            for candidate in (
                root / "models" / "lobby.field.npz",
                root / "field_v1" / "models" / "lobby.field.npz",
            ):
                if candidate.is_file():
                    geometry_path = candidate
                    break
        return cls(ply_path=ply, geometry_path=geometry_path)

    def render(self, rx_xyz: np.ndarray | list[float], rx_yaw_rad: float) -> np.ndarray:
        pos = np.asarray(rx_xyz, dtype=np.float32)
        eta = float(rx_yaw_rad)
        key = (round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4), round(eta, 4))
        if key in self._cache:
            return self._cache[key]

        if self._mode == "cuda_gs":
            img = self._render_cuda(pos, eta)
        elif self._xyz is not None and self._rgb is not None:
            img = self._render_points(pos, eta)
        else:
            img = np.full((self.height, self.width, 3), 240, dtype=np.uint8)

        if len(self._cache) > 2048:
            self._cache.clear()
        self._cache[key] = img
        return img

    @torch.no_grad()
    def _render_cuda(self, pos: np.ndarray, eta: float) -> np.ndarray:
        xyz, opa, scales, rots, shs, pmat, Settings, Rasterizer = self._gs
        r, t = _camera_matrix(pos, eta)
        w2c = torch.eye(4, device="cuda")
        w2c[:3, :3] = torch.from_numpy(r).cuda()
        w2c[:3, 3] = torch.from_numpy(t).cuda()
        viewmat = w2c.T.contiguous()
        full_proj = viewmat @ pmat.T
        settings = Settings(
            image_height=self.height,
            image_width=self.width,
            tanfovx=1.0,
            tanfovy=float(self.height) / float(self.width),
            bg=torch.zeros(3, device="cuda"),
            scale_modifier=1.0,
            viewmatrix=viewmat,
            projmatrix=full_proj,
            sh_degree=3,
            campos=torch.from_numpy(pos).cuda(),
            prefiltered=False,
            debug=False,
        )
        rendered = Rasterizer(raster_settings=settings)(
            means3D=xyz,
            means2D=torch.zeros_like(xyz),
            shs=shs,
            colors_precomp=None,
            opacities=opa,
            scales=scales,
            rotations=rots,
            cov3D_precomp=None,
        )[0]
        return (rendered.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

    def _render_points(self, pos: np.ndarray, eta: float) -> np.ndarray:
        assert self._xyz is not None and self._rgb is not None
        r, _ = _camera_matrix(pos, eta)
        cam = (self._xyz - pos[None, :]) @ r.T
        z = cam[:, 2]
        fx = self.width / 2.0
        cx, cy = self.width / 2.0, self.height / 2.0
        valid = z > 0.12
        if not valid.any():
            return np.full((self.height, self.width, 3), 235, dtype=np.uint8)
        cam = cam[valid]
        z = z[valid]
        cols = self._rgb[valid]
        u = np.rint(cam[:, 0] * fx / z + cx).astype(np.int32)
        v = np.rint(cam[:, 1] * fx / z + cy).astype(np.int32)
        in_view = (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        if not in_view.any():
            return np.full((self.height, self.width, 3), 235, dtype=np.uint8)
        u, v, z, cols = u[in_view], v[in_view], z[in_view], cols[in_view]
        order = np.argsort(z)[::-1]
        canvas = np.full((self.height, self.width, 3), 215, dtype=np.uint8)
        u_s, v_s, c_s = u[order], v[order], cols[order]
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
            uu = np.clip(u_s + du, 0, self.width - 1)
            vv = np.clip(v_s + dv, 0, self.height - 1)
            canvas[vv, uu] = c_s
        return canvas
