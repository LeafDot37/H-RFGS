"""Geometry -> TX-conditioned field -> channel tensor -> spectra and optimal complex beam."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from .operators import element_positions
from .geometry import OpticalScene, point_xyz, C
from .heads import TransportHead, Filter, independent, describe, fft, inv
from .unitary import iso_operator
from .aperture import Dense, Support, features_at_link
from .diffuse import Diffuse, ContextDiffuse, Expanded
from .correlated import Correlated, MODES as CORRELATED_MODES
from .balanced import balance
from .calibration import PathCalibration
from .coherent import Coherent, refine
from .energy import DelayTransport, correct


@dataclass(frozen=True)
class Panel:
    """TX panel with a half-wavelength spacing. Yaw is in radians about positive z."""

    rows: int = 1
    columns: int = 1
    pattern: str = "iso"
    yaw: float = 0.0

    def __post_init__(self):
        if not all(isinstance(k, int) and k > 0 for k in (self.rows, self.columns)):
            raise ValueError("TX panel dimensions must be positive integers")
        if self.pattern not in ("iso", "tr38901") or not np.isfinite(self.yaw):
            raise ValueError("Invalid pattern or yaw")

    @property
    def size(self):
        return self.rows * self.columns

    def factors(self, u):
        """First row is always the reference. It also serves as a 1x1 isotropic output."""
        reference = torch.ones(1, len(u), dtype=torch.complex64, device=u.device)
        if self.size == 1 and self.pattern == "iso":
            return reference
        y, z = torch.as_tensor(
            np.stack(element_positions(self.rows, self.columns)), device=u.device, dtype=u.dtype
        )
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        vy = c * u[:, 1] - s * u[:, 0]
        vz = u[:, 2]
        phase = 2 * np.pi * (y[:, None] * vy[None] + z[:, None] * vz[None])
        if self.pattern == "tr38901":
            vx = c * u[:, 0] + s * u[:, 1]
            az = torch.atan2(vy, vx)
            el = torch.asin(vz.clamp(-1, 1))
            gain = 10.0 ** (
                (8 - (12 * (az.square() + el.square()) / (65 * np.pi / 180) ** 2).clamp_max(30))
                / 20
            )
        else:
            gain = torch.ones_like(vy)
        return torch.cat((reference, torch.polar(gain[None].expand_as(phase), phase)))


@dataclass
class Link:
    """One channel for every unit-amplitude TX antenna, indexed as [TX, RX, delay]."""

    basis: torch.Tensor
    loading: torch.Tensor
    reference_db: tuple[float, float]
    los_gate: torch.Tensor
    path_delay_ns: torch.Tensor
    reflection: torch.Tensor
    echo: torch.Tensor
    gain: torch.Tensor
    loading_q: torch.Tensor | None = None
    path_gains: torch.Tensor | None = None
    rotation_cosine: torch.Tensor | None = None

    def loading_for(self, weights=None):
        """Relative diagonal loading for MVDR, invariant to a common TX gain."""
        if self.loading_q is None:
            return self.loading
        if weights is None:
            raise ValueError("Provide a TX vector to select an array loading")
        w = torch.as_tensor(weights, device=self.basis.device, dtype=self.basis.dtype)
        if w.shape != (len(self.basis),) or not w.isfinite().all() or w.norm() == 0:
            raise ValueError("Invalid TX vector")
        w = w / w.norm()
        return (w.conj() @ (self.loading_q @ w)).real.clamp_min(1.0e-10)

    def response(self, weights=None):
        if weights is None:
            if len(self.basis) != 1:
                raise ValueError("Supply complex TX weights or use link.optimal()")
            return self.basis[0]
        weights = torch.as_tensor(weights, device=self.basis.device, dtype=self.basis.dtype)
        if (
            weights.shape != (len(self.basis),)
            or not torch.isfinite(weights).all()
            or weights.norm() == 0
        ):
            raise ValueError("Expected one finite weight per TX and at least one nonzero value")
        return (self.basis * weights[:, None, None]).sum(0)

    def gram(self):
        """Return the Hermitian Q satisfying ||H(w)||² = wᴴ Q w."""
        b = self.basis.flatten(1).to(torch.complex128)
        return b.conj() @ b.T

    def powers(self, beams):
        """Received powers for rows of a complex codebook, without rendering K full channels.

        Like response(), this respects each supplied amplitude. Normalize rows
        before calling to compare equal transmit powers.
        """
        w = torch.as_tensor(beams, device=self.basis.device, dtype=torch.complex128)
        if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] != len(self.basis):
            raise ValueError("Expected [number of beams, number of TX antennas]")
        if not torch.isfinite(w).all() or (w.norm(dim=1) == 0).any():
            raise ValueError("Every beam must be finite and nonzero")
        return ((w @ self.gram().T) * w.conj()).sum(1).real.clamp_min(0.0)

    def probes(self, count=2, *, phase_only=False, phase_bits=None):
        """Unit beam candidates in descending predicted power order.

        These are the right singular vectors of the array response. Quantizing
        the phases also forces a constant amplitude on all TX antennas.
        """
        if type(count) is not int or count < 1 or count > len(self.basis):
            raise ValueError("The requested beam count exceeds the panel dimension")
        if phase_bits is not None and (type(phase_bits) is not int or not 1 <= phase_bits <= 16):
            raise ValueError("Use 1 to 16 bits for the phase shifters")
        _, v = torch.linalg.eigh(self.gram())
        w = v[:, -count:].flip(1).T
        # Fix the arbitrary common phase before optional quantization.
        phi = torch.angle(w.gather(1, w.abs().argmax(1, keepdim=True)))
        w = w * torch.exp(-1j * phi)
        if phase_only or phase_bits is not None:
            theta = torch.angle(w)
            if phase_bits is not None:
                step = 2 * torch.pi / (2**phase_bits)
                theta = torch.round(theta / step) * step
            w = torch.exp(1j * theta) / len(self.basis) ** 0.5
        return w.to(self.basis.dtype)

    def optimal(self, phase_only=False):
        """Power-optimal unit complex beam. Phase-only projection is approximate."""
        return self.probes(1, phase_only=phase_only)[0]

    def choose_probe(self, reports_db, *, phase_only=False, phase_bits=None):
        """Select a previously sounded beam using its externally measured power."""
        reports = torch.as_tensor(reports_db, device=self.basis.device, dtype=torch.float64)
        if reports.ndim != 1 or not torch.isfinite(reports).all():
            raise ValueError("Provide one finite received power per probe")
        return self.probes(len(reports), phase_only=phase_only, phase_bits=phase_bits)[
            reports.argmax()
        ]


class FieldModel:
    """A frozen field. Its inputs contain no view index or transmitter identity."""

    def __init__(
        self,
        geometry,
        weights,
        correction=None,
        projection=None,
        device="cpu",
        *,
        calibration=None,
        coherent=None,
        energy=None,
        energy_mode="both",
    ):
        dev = torch.device(device)
        self.device = dev
        self.weights = Path(weights)
        ck = torch.load(self.weights, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        if ck.get("base") not in ("visual-30000", "synthetic-room") or cfg["mode"] not in (
            "amplitude", "angular"
        ):
            raise ValueError("Expected a visual field checkpoint or the synthetic demo")
        self.name = cfg["name"]
        self.path_calibration = None
        if calibration is not None:
            a = torch.load(calibration, map_location="cpu", weights_only=True)
            if (
                a["parent"] != hashlib.sha256(self.weights.read_bytes()).hexdigest()
                or a["config"]["base"] != self.name
                or a["config"]["mode"] != "joint"
            ):
                raise ValueError("The 4x4 calibration does not match the reference field")
            self.path_calibration = PathCalibration().to(dev)
            self.path_calibration.load_state_dict(a["state"])
            self.path_calibration.eval()
        self.head = TransportHead(cfg["mode"]).to(dev)
        self.head.load_state_dict(ck["state"])
        self.head.eval()
        self.scale = tuple(float(t) for t in ck["ref"])
        self.filter = None
        self.correction = None
        if correction is not None:
            extra = torch.load(correction, map_location="cpu", weights_only=True)
            c = extra["config"]
            if (
                extra["parent"] != hashlib.sha256(self.weights.read_bytes()).hexdigest()
                or c["base"] != self.name
            ):
                raise ValueError("The filter checkpoint belongs to a different parent field")
            if tuple(extra["ref"]) != self.scale:
                raise ValueError("Inconsistent reference ranges")
            kind = c["mode"]
            if kind in ("shrink", "power", "offset"):
                ctor = Diffuse
            elif kind in CORRELATED_MODES:
                ctor = Correlated
            elif kind in ("pooled", "depth", "global", "deep"):
                ctor = Expanded
            elif kind in ("support", "context"):
                ctor = ContextDiffuse
            elif kind in ("dense", "flux", "residual"):
                ctor = Dense
            elif kind in ("peak", "geo", "joint"):
                ctor = Support
            elif kind in ("scalar", "diag", "mix", "tight"):
                ctor = Filter
            else:
                raise ValueError(f"Unknown angular head {kind}")
            self.filter = ctor(kind).to(dev)
            self.filter.load_state_dict(extra["state"])
            self.filter.eval()
            self.correction = c["name"]
            if projection is None:
                projection = c.get("projection", "linear")
        elif projection not in (None, "linear"):
            raise ValueError("Channel projection needs an angular correction checkpoint")
        self.projection = projection or "linear"
        if isinstance(self.filter, Diffuse) and self.projection == "linear":
            raise ValueError("The covariance correction requires a common unitary projection")
        if self.projection == "balanced" and not isinstance(self.filter, Diffuse):
            raise ValueError("The balanced projection needs a diffuse covariance head")
        if self.projection not in (
            "linear",
            "coherent",
            "block",
            "power",
            "exact",
            "tap",
            "balanced",
        ):
            raise ValueError("Unknown projection")
        self.coherent = None
        if coherent is not None:
            state = torch.load(coherent, map_location="cpu", weights_only=True)
            if (
                correction is None
                or self.projection != "coherent"
                or state["source_sha"] != hashlib.sha256(Path(correction).read_bytes()).hexdigest()
                or state["config"]["source"] != self.correction
            ):
                raise ValueError(
                    "The coherent head requires its original angular checkpoint and projection"
                )
            self.coherent = Coherent(state["config"]["mode"]).to(dev)
            self.coherent.load_state_dict(state["state"])
            self.coherent.eval()
        self.energy = None
        self.energy_mode = energy_mode
        if energy_mode not in ("both", "delay", "dominant"):
            raise ValueError("Unknown energy mode")
        if energy is not None:
            state = torch.load(energy, map_location="cpu", weights_only=True)
            info = state["config"]
            if (
                correction is None
                or coherent is not None
                or calibration is not None
                or self.projection != "coherent"
                or info["source"] != self.correction
                or info["source_sha"] != hashlib.sha256(Path(correction).read_bytes()).hexdigest()
                or tuple(state["ref"]) != self.scale
            ):
                raise ValueError("Energy calibration requires its matching 1x1 channel checkpoint")
            self.energy = DelayTransport(info["dim"]).to(dev)
            self.energy.load_state_dict(state["state"])
            self.energy.eval()
        elif energy_mode != "both":
            raise ValueError("Selecting a calibration mode requires energy weights")
        self.scene = OpticalScene(geometry, dev, clean=cfg["scene"] == "clean")

    @torch.no_grad()
    def illuminate(self, tx, panel=None):
        return TransmitterField(self, tx, Panel() if panel is None else panel)

    @torch.no_grad()
    def receiver(self, rx, yaw):
        """Prepare a fixed receiver for reuse across changes to the transmitter."""
        return Receiver(self, rx, yaw)


@dataclass
class Recommendation:
    """Best of the supplied transmitters for this receiver, with a unit-power beam."""

    index: int
    tx: np.ndarray
    panel: Panel
    weights: torch.Tensor
    powers: torch.Tensor
    link: Link


class Receiver:
    """Fixed receiving geometry. The cache is independent of the transmitter."""

    def __init__(self, model, rx, yaw):
        self.model = model
        self.rx = point_xyz(rx).copy()
        self.yaw = float(yaw)
        if not np.isfinite(self.yaw):
            raise ValueError("RX yaw must be finite")
        scene = model.scene
        b = scene.leg(self.rx, source=False)
        cs, sn = b.direction.new_tensor([np.cos(self.yaw), np.sin(self.yaw)])
        u = b.direction
        vx, vy, vz = u[:, 0] * cs + u[:, 1] * sn, -u[:, 0] * sn + u[:, 1] * cs, u[:, 2]
        el = torch.asin(vz.clamp(-1.0, 1.0))
        az = torch.atan2(vy, vx)
        gain = 10.0 ** (
            (8.0 - (12.0 * (az.square() + el.square()) / (65 * np.pi / 180) ** 2).clamp_max(30.0))
            / 20.0
        )
        phase = 2 * np.pi * torch.stack([vy, vz], 1) @ scene.yz
        steering = torch.polar(torch.ones_like(phase), phase)
        self.leg = b
        self.gain = gain
        self.steering = steering

    def query(self, field):
        return field.query_receiver(self)

    @torch.no_grad()
    def recommend(self, fields, *, phase_only=False, phase_bits=None):
        """Choose the largest predicted receive power from an iterable of TX fields.

        Evaluate every provided pose once. Full complex beams maximize the
        model's power at each pose. Phase-only projections are approximations.
        No target channel or real probe power enters this ranking.
        """
        best = None
        powers = []
        for j, field in enumerate(fields):
            link = self.query(field)
            w = link.probes(1, phase_only=phase_only, phase_bits=phase_bits)[0]
            power = link.powers(w[None])[0]
            powers.append(power)
            if best is None or power > powers[best[0]]:
                best = (j, field.tx.copy(), field.panel, w, link)
        if best is None:
            raise ValueError("Provide at least one candidate TX")
        j, pos, panel, w, link = best
        return Recommendation(j, pos, panel, w, torch.stack(powers), link)


class TransmitterField:
    """Cache only the incident rays, relative scattering amplitudes and panel response for one TX."""

    def __init__(self, model, tx, panel):
        self.model = model
        self.tx = point_xyz(tx).copy()
        self.panel = panel
        if model.coherent is not None and (panel.size != 1 or panel.pattern != "iso"):
            raise ValueError(
                "The coherent correction uses a single isotropic reference transmitter"
            )
        if model.energy is not None and (panel.size != 1 or panel.pattern != "iso"):
            raise ValueError("Power and delay correction requires a 1x1 isotropic transmitter")
        if model.path_calibration is not None and (panel.rows, panel.columns) != (4, 4):
            raise ValueError("The path calibration is limited to 4x4 TX panels")
        if model.projection == "balanced" and (panel.rows, panel.columns) != (4, 4):
            raise ValueError("The balanced projection needs a 4 x 4 TX panel")
        self.incident = model.scene.leg(tx, source=True)
        self.rf_amplitude = model.head.incident(model.scene, self.incident)
        self.pattern = panel.factors(self.incident.direction)

    @torch.no_grad()
    def query(self, rx, yaw):
        """Render a 10x10 TR 38.901 receiver at the given position and yaw."""
        return self.query_receiver(self.model.receiver(rx, yaw))

    @torch.no_grad()
    def query_receiver(self, receiver):
        """Evaluate the TX field using an already prepared receiver."""
        return self._propagate(receiver)

    def _propagate(self, receiver, *, stage=None, trace=None):
        """Same propagation with gradients available to training routines."""
        if receiver.model is not self.model:
            raise ValueError("Receiver and transmitter must belong to the same field model")
        rx, yaw = receiver.rx, receiver.yaw
        if np.linalg.norm(rx - self.tx) < 0.05:
            raise ValueError("Use a TX-RX separation of at least 5 cm")
        model = self.model
        scene = model.scene
        head = model.head
        a = self.incident
        b = receiver.leg
        d = scene.paths(self.tx, rx, yaw)
        f, tau, path = d["query"], d["time"], d["path"]
        u = b.direction
        gain = receiver.gain
        steering = receiver.steering
        ai, bi = a.incidence, b.incidence
        facing = 0.12 + 0.88 * torch.sigmoid(16 * ai * bi)
        mirror = (0.5 - 0.5 * (a.direction * b.direction).sum(1) + ai * bi).clamp(0, 1)
        broad = facing * (0.1 + 0.9 * ai.abs()).sqrt() * (0.3 + 0.7 * mirror**3).sqrt()
        blockage = a.blockage + b.blockage
        kernel = a.carrier * b.carrier * scene.area_factor * gain
        broad = broad * torch.exp(-0.65 * blockage)
        sharp = (
            facing * (0.1 + 0.9 * ai.abs()).sqrt() * mirror.pow(2.5) * torch.exp(-1.4 * blockage)
        )
        weights = torch.stack([torch.ones_like(broad), broad, sharp])
        index = ((a.distance + b.distance) * 2e9 / C).floor().long().clamp_(0, 255)

        def scatter(amplitudes):
            target = torch.zeros(len(amplitudes), 256, 100, device=u.device, dtype=torch.complex64)
            # A bounded workspace also works on machines with a small GPU.
            for j in range(0, len(amplitudes), 4):
                amp = amplitudes[j : j + 4]
                target[j : j + len(amp)].index_add_(1, index, amp[:, :, None] * steering[None])
            return target.transpose(1, 2)

        bank = scatter(weights * kernel[None])
        scales = bank.norm(dim=(1, 2)).clamp_min(1e-18)
        bank = bank / scales[:, None, None]
        # Canonicalize the small normalized bank identically to training.
        bank = torch.view_as_complex(torch.view_as_real(bank).contiguous().half().float())
        q = torch.cat([independent(f, path, tau, scales, bank), f])
        if stage == "features":
            return q, d["feat"], d["valid"]
        if self.rf_amplitude is not None:
            coeff = kernel * broad * self.rf_amplitude
            diffuse = scatter(self.pattern * coeff[None])
            diffuse = diffuse / diffuse[0].norm().clamp_min(1e-10)
        else:
            c, angle = head.mixture(q, bank, scales)
            coeff = kernel * (c[:, None] * weights).sum(0)
            diffuse = scatter(self.pattern * coeff[None])
            diffuse = inv(fft(diffuse) * angle[None, :, None])
        reflected = F.normalize((b.position[None] - d["xyz"]) * scene.flip, dim=1)
        pat = self.panel.factors(reflected)
        h, ld, gate, amp, echo = head(
            q, diffuse, d["feat"], path[None] * pat[..., None], tau, d["valid"]
        )
        if stage == "base_training":
            return h, ld, gate, amp, echo, d
        if stage == "path_training":
            return h, q, d["feat"], path, tau, d["valid"], gate, amp, echo, pat, reflected
        if trace is not None:
            trace.update(raw=h[1:], base_loading=ld)
        factor = torch.ones((), device=u.device)
        loading_q = None
        path_gains = None
        if model.path_calibration is not None:
            h, path_gains = model.path_calibration.apply_array(
                h, q, d["feat"], path, tau, d["valid"], gate, amp, echo, pat, reflected,
                trace=trace,
            )
        if trace is not None:
            trace["calibrated"] = h[1:]
        if stage == "calibrated":
            # Training uses the auxiliary isotropic row in addition to panel elements.
            return h, ld, q, a, b
        rotation_cosine = None
        if model.filter is not None:
            raw = h
            g, features = describe(q[None], h[:1], ld[None])
            if isinstance(model.filter, (Dense, Diffuse)):
                feature_mode = getattr(model.filter, "features_mode", model.filter.mode)
                features = features_at_link(feature_mode, scene, a, b, q, h, ld)
            if model.projection == "linear":
                z, reg = model.filter(g, features, h, ld[None])
                factor = z[0].norm() / h[0].norm().clamp_min(1e-20)
                h = z
            else:
                target, reg = model.filter(g, features, h[:1], ld[None])
                if model.projection == "balanced":
                    h, factor, loading_q = balance(
                        model.filter, scene, a, b, q, h, ld, self.pattern, target
                    )
                else:
                    h, factor = iso_operator(h, target, model.projection)
            ld = reg[0]
            if model.coherent is not None:
                h, rotation_cosine = refine(
                    model.coherent, g, features, raw, h, d["feat"], path, tau, d["valid"], gate, amp
                )
            if stage == "before_energy":
                return g, features, raw, h, ld
            if model.energy is not None:
                h, new_loading = correct(
                    model.energy, g, features, raw, h, ld[None], mode=model.energy_mode
                )
                ld = new_loading[0]
                factor = h[0].norm() / raw[0].norm().clamp_min(1.0e-20)
        if not h.isfinite().all() or not ld.isfinite():
            raise FloatingPointError("Nonfinite channel prediction")
        return Link(
            h[-self.panel.size :],
            ld,
            model.scale,
            gate,
            tau,
            amp,
            echo,
            factor,
            loading_q,
            path_gains,
            rotation_cosine,
        )
