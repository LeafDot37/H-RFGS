"""Geometry-only preprocessing and leg integration for the 2.4 GHz optical field.

The input coordinate frame and units must match the optical reconstruction. All
positions are in metres. Both inference and training use a 40 cm source exclusion
sphere for the clean field. Only the transmitter end is treated this way.
"""

from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from scipy.signal import find_peaks
import torch
from torch.nn import functional as F
from .operators import element_positions

C = 299792458.0
FC = 2.4e9
L = C / FC
RADIUS = 0.40


def optical_input(path):
    """Load an exported optical NPZ, binary 3DGS PLY, or (capture, iteration) checkpoint."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            data = {
                name: f[name].astype(np.float32, copy=False) for name in ("x", "alpha", "normal")
            }
    elif suffix == ".ply":
        from scipy.spatial.transform import Rotation

        with path.open("rb") as f:
            fmt = ""
            count = 0
            props = []
            in_vertex = False
            while True:
                raw = f.readline()
                if not raw:
                    raise ValueError("Unexpected EOF while reading PLY header")
                line = raw.decode("ascii", errors="replace").strip()
                if line.startswith("format "):
                    fmt = line.split()[1]
                elif line.startswith("element "):
                    parts = line.split()
                    in_vertex = len(parts) >= 3 and parts[1] == "vertex"
                    if in_vertex:
                        count = int(parts[2])
                elif line.startswith("property ") and in_vertex:
                    parts = line.split()
                    if parts[1] != "float":
                        raise ValueError(f"Expected float PLY property, got {line}")
                    props.append(parts[2])
                elif line == "end_header":
                    break
            if fmt != "binary_little_endian" or count <= 0:
                raise ValueError("Expected binary_little_endian 3DGS point_cloud.ply")
            arr = np.fromfile(f, dtype=np.dtype([(name, "<f4") for name in props]), count=count)
        if len(arr) != count:
            raise ValueError("Truncated PLY vertex payload")
        x = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32)
        scale = np.column_stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]]).astype(np.float32)
        q = np.column_stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]]).astype(np.float32)
        alpha = (1.0 / (1.0 + np.exp(-arr["opacity"].astype(np.float64)))).astype(np.float32)
        rot = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
        n = rot[np.arange(len(x)), :, np.argmin(scale, axis=1)].astype(np.float32)
        n[np.sum(n * (x - x.mean(axis=0, dtype=np.float64)), axis=1) > 0] *= -1
        data = dict(x=x, alpha=alpha, normal=n)
    else:
        from scipy.spatial.transform import Rotation

        # The upstream capture includes NumPy scalars in its optimizer metadata.
        # Keep the restricted loader, and limit the extra scalar types to this read.
        from contextlib import nullcontext

        allowed = [
            np.core.multiarray.scalar,
            np.dtype,
            type(np.dtype(np.float64)),
            type(np.dtype(np.float32)),
        ]
        safe = getattr(torch.serialization, "safe_globals", None)
        if np.core.multiarray.scalar.__module__ != "numpy.core.multiarray":
            allowed.append((np.core.multiarray.scalar, "numpy.core.multiarray.scalar"))
        with safe(allowed) if safe else nullcontext():
            obj, _ = torch.load(path, map_location="cpu", weights_only=True)
        if len(obj) < 7:
            raise ValueError("Expected a visual 3DGS checkpoint")
        x = obj[1].detach().float().numpy()
        scale = obj[4].detach().float().numpy()
        q = obj[5].detach().float().numpy()
        alpha = torch.sigmoid(obj[6].detach().float()).flatten().numpy()
        # 3DGS stores scalar-first quaternions. The shortest principal axis gives the normal.
        rot = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
        n = rot[np.arange(len(x)), :, np.argmin(scale, axis=1)].astype(np.float32)
        n[np.sum(n * (x - x.mean(axis=0, dtype=np.float64)), axis=1) > 0] *= -1
        data = dict(x=x, alpha=alpha, normal=n)
    n = len(data["x"])
    if (
        n == 0
        or data["normal"].shape != (n, 3)
        or data["x"].shape != (n, 3)
        or data["alpha"].shape != (n,)
    ):
        raise ValueError("Expected x and normal with shape (N,3), alpha with shape (N,)")
    if (
        not all(np.isfinite(v).all() for v in data.values())
        or not ((data["alpha"] >= 0) & (data["alpha"] <= 1)).all()
    ):
        raise ValueError("Optical data must be finite with opacity in [0,1]")
    return data


def point_xyz(point):
    a = np.asarray(point, dtype=np.float64)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("Expected three finite Cartesian coordinates")
    return a


def make_scene(g, return_tables=False):
    """Extract supported planar reflection candidates and two soft density volumes."""
    mask = g["alpha"] > 0.20
    x = g["x"][mask]
    n = abs(g["normal"][mask])
    op = g["alpha"][mask]
    planes = []
    for ax in range(3):
        pts = x[n[:, ax] > 0.88]
        hist, edges = np.histogram(pts[:, ax], bins=np.arange(-25.01, 25.02, 0.02))
        h = gaussian_filter1d(hist.astype(float), 1.2)
        p = find_peaks(h, distance=6, height=100)[0]
        ids = p[np.argsort(-h[p])[:9]]
        for idx in ids:
            level = edges[idx] + 0.01
            near = pts[abs(pts[:, ax] - level) < 0.065]
            if len(near) < 130:
                continue
            level = float(np.median(near[:, ax]))
            other = [j for j in range(3) if j != ax]
            planes.append((ax, level, near, cKDTree(near[:, other])))
    # Optical-density volume with a soft cap per occupied voxel.
    low = np.percentile(x, 0.02, axis=0) - 0.5
    high = np.percentile(x, 99.98, axis=0) + 0.5
    step = 0.065
    shape = np.ceil((high - low) / step).astype(int)
    target = np.zeros(shape, dtype=np.float32)
    idx = np.rint((x - low) / step).astype(int)
    good = ((idx >= 0) & (idx < shape)).all(1)
    np.add.at(target, tuple(idx[good].T), op[good])

    def density(v):
        return gaussian_filter(1 - np.exp(-target), sigma=v)

    volumes = [density(0.8), density(1.8)]

    if return_tables:
        return planes, low, step, volumes
    return planes, _blockage(low, step, volumes)


def _blockage(low, step, volumes):
    def blockage(a, b, source=False, clear=False):
        # Ignore reflection endpoints to avoid self-occlusion.
        delta = b - a
        length = np.sqrt((delta**2).sum(-1))
        u = np.clip(0.15 / (length + 1e-8), 0, 0.45)
        t = u[..., None] + (1 - 2 * u[..., None]) * np.linspace(0, 1, 96)
        q = a[..., None, :] + t[..., None] * delta[..., None, :]
        ix = ((q - low) / step).reshape(-1, 3).T
        out = []
        for vol in volumes:
            occ = map_coordinates(vol, ix, order=1, mode="constant", cval=0.0).reshape(t.shape)
            if source:
                # The ray grid and its integration weights remain unchanged outside the TX exclusion sphere.
                path_dist = t * length[..., None]
                if clear:
                    occ = np.where(path_dist < RADIUS, 0.0, occ)
            out.extend([occ.max(-1), np.log1p(occ.mean(-1) * length / step)])
        return np.stack(out, axis=-1)

    return blockage


def simplify(data, device, width=0.08):
    """Reduce visible Gaussians to area, normals, confidence and occupancy in 8 cm voxels."""
    valid = data["alpha"] > 0.15
    points = data["x"][valid]
    normal = data["normal"][valid]
    alpha = data["alpha"][valid]
    low = np.percentile(points, 0.02, axis=0) - 0.25
    high = np.percentile(points, 99.98, axis=0) + 0.25
    ok = ((points > low) & (points < high)).all(1)
    points = points[ok]
    normal = normal[ok]
    alpha = alpha[ok]
    shape = np.ceil((high - low) / width).astype(int) + 1
    idx = np.rint((points - low) / width).astype(int)
    vox = np.zeros(shape, dtype=np.float32)
    np.add.at(vox, tuple(idx.T), alpha)
    coord, k = np.unique(idx, axis=0, return_inverse=True)
    k = k.flatten()
    sums = np.bincount(k, alpha)

    def avg(vals):
        return np.stack([np.bincount(k, v * alpha) / sums for v in vals.T], 1)

    xyz = avg(points)
    cov = avg((normal[:, :, None] * normal[:, None, :]).reshape(-1, 9)).reshape(-1, 3, 3)
    eig, vec = np.linalg.eigh(cov)
    n = vec[:, :, -1]
    weight = 1.0 - np.exp(-sums)
    conf = eig[:, -1]
    mask = weight > 0.16
    occ = 1.0 - np.exp(-vox)
    field = np.stack([gaussian_filter(occ, sigma=v) for v in [0.7, 1.5]], axis=0)

    payload = dict(
        center=xyz[mask],
        normal=n[mask],
        alpha=weight[mask],
        conf=conf[mask],
        low=low,
        extent=width * (shape - 1),
        volume=field,
        step=width,
    )
    return {k: torch.as_tensor(a, dtype=torch.float32, device=device) for k, a in payload.items()}


def attenuation(scene, pos, clear=True):
    # A soft Gaussian occupancy integral on each leg. No RT mesh or material map.
    x = scene["center"]
    d = x - pos[None, :]
    dist = d.norm(dim=-1).clamp_min(0.03)
    step = scene["step"]
    tau = (0.14 / dist).clamp_max(0.45)
    t = torch.linspace(0, 1, 96, device=x.device)
    vals = []
    volume = scene["volume"][None]
    for j in range(0, len(x), 8192):
        sl = slice(j, j + 8192)
        mu = tau[sl, None] + (1.0 - 2 * tau[sl, None]) * t[None]
        s = (pos[None, None] + mu[..., None] * d[sl, None] - scene["low"]) / scene["extent"] * 2 - 1
        occ = F.grid_sample(
            volume,
            s.flip(-1)[None, None],
            mode="bilinear",
            align_corners=True,
            padding_mode="zeros",
        )[0, :, 0]
        path_dist = mu * dist[sl, None]
        if clear:
            occ = occ * (path_dist >= RADIUS).float()[None]
        integral = occ.mean(-1) * dist[sl][None] / step
        vals.append(torch.stack([integral[0], integral[1], occ[0].amax(1), occ[1].amax(1)], 1))
    return torch.cat(vals)


def synth(scene, tx, rx, yaw, clear=True):
    planes, blockage = scene
    eye = np.eye(3)
    t = np.asarray(tx, dtype=np.float64)
    r = np.asarray(rx, dtype=np.float64)
    f = []
    images = []
    m = []

    direct_features = blockage(t, r, True, clear)
    direction = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)
    dt = np.linalg.norm(t - r, axis=-1)
    for ax, h, cloud, tree in planes:
        z = t.copy()
        z[:, ax] = 2 * h - t[:, ax]
        v = z - r
        dl = np.linalg.norm(v, axis=-1)
        mu = (h - r[:, ax]) / np.where(abs(v[:, ax]) > 1e-7, v[:, ax], 1e-7)
        mu = np.clip(mu, 0, 1)
        a = r + mu[:, None] * v
        keep = ((t[:, ax] - h) * (r[:, ax] - h) > 0.0025) & (dl > dt + 0.001)
        other = [j for j in range(3) if j != ax]
        dist, near = tree.query(a[:, other], k=12)
        local = cloud[near, ax]
        if clear:
            keep &= np.linalg.norm(a - t, axis=-1) >= RADIUS
        visibility = blockage(t, a, True, clear) + blockage(a, r)
        norm = abs(direction(v)[:, ax])
        x = np.column_stack(
            [
                np.tile(eye[ax], (len(t), 1)),
                np.full(len(t), h / 10.0),
                a / 10.0,
                np.log1p(dl) / 3,
                (dl - dt) / 10,
                mu,
                norm,
                np.sqrt(np.maximum(1.0 - norm**2, 0.0)),
                dist[:, [0, 3, -1]].clip(0.0, 1.5),
                np.log1p(dist[:, 0] * 10.0),
                (local.mean(1) - h) * 20,
                local.std(1) * 20,
                np.full(len(t), np.log(len(cloud)) / 10),
                visibility,
                abs(direction(a - r)[:, 2]),
                abs(direction(a - t)[:, 2]),
            ]
        )
        f.append(x)
        images.append(z)
        m.append(keep)

    source = np.stack([t] + images, axis=1)
    v = source - r[:, None, :]
    d = np.linalg.norm(v, axis=-1).clip(0.05, None)
    u = v / d[..., None]
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    local = np.stack(
        [c * u[:, :, 0] + s * u[:, :, 1], -s * u[:, :, 0] + c * u[:, :, 1], u[:, :, 2]], -1
    )
    az = np.arctan2(local[:, :, 1], local[:, :, 0])
    el = np.arcsin(local[:, :, 2].clip(-1.0, 1.0))
    gain = 10 ** (
        (8 - np.minimum(30, 12 * ((np.degrees(az) / 65) ** 2 + (np.degrees(el) / 65) ** 2))) / 20.0
    )
    amp = gain * L / (4 * np.pi * d)
    y, z = element_positions(10, 10)
    phase = 2 * np.pi * (local[:, :, 1, None] * y + local[:, :, 2, None] * z - d[..., None] / L)
    transfer = amp[:, :, None] * np.exp(1j * phase)
    ns = d / C * 1.0e9
    features = np.concatenate(
        [
            np.stack(f, axis=1),
            local[:, 1:],
            np.log(gain[:, 1:, None]),
            np.log(amp[:, 1:, None]) + 7,
        ],
        axis=-1,
    )
    assert np.isfinite(features).all() and np.isfinite(transfer).all()
    return dict(
        path=transfer.astype(np.complex64),
        time=ns.astype(np.float32),
        feat=features.astype(np.float32),
        query=np.column_stack(
            [
                direct_features,
                t / 10,
                r / 10,
                np.sin(yaw),
                np.cos(yaw),
                local[:, 0],
                np.log(gain[:, 0]),
            ]
        ).astype(np.float32),
        valid=np.stack(m, axis=1),
        xyz=source.astype(np.float32),
    )


@dataclass(frozen=True)
class Leg:
    position: torch.Tensor
    direction: torch.Tensor
    distance: torch.Tensor
    incidence: torch.Tensor
    blockage: torch.Tensor
    carrier: torch.Tensor


class OpticalScene:
    """Stationary optical geometry shared by every transmitter and receiver."""

    def __init__(self, path, device="cpu", clean=True):
        self.device = torch.device(device)
        self.clean = clean
        if str(path).lower().endswith(".field.npz"):
            from .support import load_support
            self.planes, self.surface = load_support(path, self.device)
        else:
            data = optical_input(path)
            self.planes = make_scene(data)
            self.surface = simplify(data, self.device)
        if not self.planes[0]:
            raise ValueError("No supported axis-aligned optical planes")
        g = self.surface
        self.xyz, self.normals = g["center"], g["normal"]
        self.area_factor = (
            g["alpha"].sqrt() * g["step"] * (0.45 + 0.55 * g["conf"].sqrt()) * L / (4 * np.pi)
        )
        self.yz = torch.as_tensor(
            np.stack(element_positions(10, 10)), device=self.device, dtype=torch.float32
        )
        axis = [p[0] for p in self.planes[0]]
        self.flip = torch.ones(len(axis) + 1, 3, device=self.device)
        self.flip[1:, :].scatter_(1, torch.tensor(axis, device=self.device)[:, None], -1.0)

    def leg(self, point, source):
        pos = torch.as_tensor(point_xyz(point), dtype=torch.float32, device=self.device)
        delta = self.xyz - pos[None]
        dist = delta.norm(dim=-1).clamp_min(1e-6)
        u = delta / dist[:, None]
        incidence = (u * self.normals).sum(1)
        clear = source and self.clean
        # Keep the rounding of the training cache at the geometry boundary.
        occ = attenuation(self.surface, pos, clear).half().float()
        block = 0.65 * occ[:, 0] + 0.35 * occ[:, 1]
        carrier = torch.exp((-2j * np.pi / L) * dist) / dist.clamp_min(0.18)
        if clear:
            carrier = carrier * (dist >= RADIUS)
        return Leg(pos, u, dist, incidence, block, carrier)

    def paths(self, tx, rx, yaw):
        d = synth(
            self.planes,
            point_xyz(tx)[None],
            point_xyz(rx)[None].astype(np.float32),
            np.array([yaw], dtype=np.float64),
            self.clean,
        )
        return {k: torch.as_tensor(a[0], device=self.device) for k, a in d.items()}
