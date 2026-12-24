"""Fast, deterministic tests without scene data or CUDA."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from hrfgs import Link, Panel, SpectrumRenderer, demo
from hrfgs.aperture import Dense, Support
from hrfgs.unitary import iso_operator


class ChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.renderer = SpectrumRenderer()

    def setUp(self):
        torch.manual_seed(573)
        self.h = torch.randn(17, 16, 64, dtype=torch.complex64)
        self.h[:, :, :3] = 0
        self.h[:, :, 32:-1] = 0
        self.target = self.h[:1] + 0.25 * torch.randn_like(self.h[:1])
        self.target[:, :, :3] = self.target[:, :, 32:-1] = 0

    def test_preserve_gram(self):
        def gram(a):
            b = a.flatten(1).to(torch.complex128)
            return b.conj() @ b.T

        w = torch.randn(16, dtype=torch.complex64)

        def beam(a):
            return (a[1:] * w[:, None, None]).sum(0)

        for mode in ["block", "power", "coherent", "exact", "tap"]:
            for goal in [self.target, 1j * self.h[:1], self.h[:1]]:
                z, g = iso_operator(self.h, goal, mode)
                assert torch.isfinite(z).all()
                self.assertLess(
                    float(
                        (gram(z) / g.double().square() - gram(self.h)).norm() / gram(self.h).norm()
                    ),
                    2.0e-6,
                )
                direct = iso_operator(torch.stack([self.h[0], beam(self.h)]), goal, mode)[0][1]
                torch.testing.assert_close(direct, beam(z), rtol=3e-6, atol=5e-6)
                if mode in ("block", "power", "coherent"):
                    torch.testing.assert_close(z.sum(-1), g * self.h.sum(-1), rtol=3e-6, atol=3e-6)
                if mode == "block":
                    pd = lambda x: x.reshape(len(x), -1, 2, 32).norm(dim=(1, 3))
                    torch.testing.assert_close(pd(z), pd(self.h) * g)
                if mode == "exact":
                    torch.testing.assert_close(z[:1], goal)
                if mode == "tap":
                    torch.testing.assert_close(z.norm(dim=1), g * self.h.norm(dim=1))
                self.assertEqual(z[:, :, :3].abs().max(), 0)
            self.assertTrue(iso_operator(self.h, self.target * 0, mode)[0].isfinite().all())

    def test_fixed_reference_linearity(self):
        # Nonzero operators must use the *same* reference PDP on every basis.
        h = torch.randn(4, 100, 256, dtype=torch.complex64)
        w = torch.randn(3, dtype=h.dtype)
        g = torch.randn(1, 58)
        local = torch.randn(1, 35, 20, 20)
        ld = torch.tensor([3e-5])
        for model in [Dense("flux"), Support("joint")]:
            with torch.no_grad():
                model.kernel[-1].weight.normal_(std=0.08)
                mix = lambda x: (w[:, None, None] * x[1:]).sum(0)
                direct = model(
                    g,
                    local[:, :20] if model.mode == "flux" else local,
                    torch.stack([h[0], mix(h)]),
                    ld,
                )[0]
                z, _ = model(g, local[:, :20] if model.mode == "flux" else local, h, ld)
                torch.testing.assert_close(mix(z), direct[1], rtol=3e-5, atol=3e-5)

    def test_angle_delay_and_beam(self):
        h = torch.zeros(4, 100, 256, dtype=torch.complex64)
        h[:, :, 18] = torch.randn(4, 100, dtype=h.dtype)
        a = torch.tensor(1.0)
        link = Link(h, a * 0.001, (-140.0, -40.0), a, a, a, a, a)
        w = link.optimal()
        y = self.renderer.render(link, w)
        q = link.gram()
        self.assertAlmostEqual(w.norm().item(), 1, 6)
        self.assertLess(
            abs(float(y["delay_power"].sum() / torch.linalg.eigvalsh(q)[-1]) - 1), 1.0e-6
        )
        self.assertLess(
            abs(float((w.cdouble().conj() @ q @ w.cdouble()).real / y["delay_power"].sum()) - 1),
            1.0e-6,
        )
        torch.testing.assert_close(link.optimal(True).abs(), torch.full((4,), 0.5))
        d = self.renderer.delay_maps(y["h"])
        self.assertTrue(d["delay_valid"].any())
        self.assertTrue((d["delay_peak_ns"][d["delay_valid"]] == 9.25).all())
        self.assertEqual(0, float(d["delay_excess_ns"].max()))
        self.assertTrue(torch.isfinite(y["mvdr_db"]).all())
        # Analytical single-tap relation with the noncoherent angular integral.
        torch.testing.assert_close(
            d["angle_energy"], y["cbf_raw"].square() / 100, rtol=6e-5, atol=8e-6
        )

    def test_balanced_projection(self):
        from hrfgs.balanced import beam_frame, synthesize

        h = self.h
        d, e = beam_frame(h[1:])
        a = torch.randn_like(h[1:])
        b = torch.randn_like(h[:1])
        z = synthesize(h[0], h[1:], d, e, a, b)

        def gram(m):
            p = m.flatten(1).cdouble()
            return p.conj() @ p.T

        for item in [h, h[:1].expand_as(h)]:
            d, e = beam_frame(item[1:])
            out = synthesize(item[0], item[1:], d, e, a, b)
            torch.testing.assert_close(gram(out), gram(item[1:]), atol=1e-4, rtol=3e-6)
            torch.testing.assert_close(out.sum(2), item[1:].sum(2), rtol=3e-5, atol=3e-5)
            self.assertTrue((out[:, :, :3] == 0).all())
            self.assertTrue((out[:, :, 32:-1] == 0).all())
        self.assertGreater(float((z - h[1:]).norm()), 0.1)
        x = torch.ones(())
        vec = torch.linspace(1e-6, 1e-3, len(d))
        link = Link(z, x * 1e-4, (-140.0, -40.0), x, x, x, x, x, (d.T * vec[None]) @ d.conj())
        w = torch.randn(16, dtype=z.dtype)
        direct = (w @ d.mH).abs().square() @ vec / w.norm().square()
        torch.testing.assert_close(link.loading_for(w), direct)
        torch.testing.assert_close(link.loading_for(-2j * w), direct)
        torch.testing.assert_close(link.loading_for(d[5]), vec[5])
        self.assertRaises(ValueError, link.loading_for, torch.zeros_like(w))
        self.assertRaises(ValueError, link.loading_for, None)
        self.assertRaises(ValueError, link.loading_for, torch.ones(2))

    def test_feedback_requires_actual_reports(self):
        x = torch.ones(())
        model = Link(self.h[1:], x, (-140.0, -40.0), x, x, x, x, x)
        w = model.probes()
        torch.testing.assert_close(w[0], model.optimal())
        torch.testing.assert_close(w @ w.mH, torch.eye(2, dtype=w.dtype))
        torch.testing.assert_close(model.choose_probe([-100, -98]), w[1])
        torch.testing.assert_close(model.choose_probe([-96, -98]), w[0])
        a = model.probes(phase_bits=3)
        torch.testing.assert_close(a.abs(), torch.ones_like(a.real) / 4.0)
        torch.testing.assert_close((4 * a) ** 8, torch.ones_like(a))
        self.assertRaises(ValueError, model.probes, 17)
        self.assertRaises(ValueError, model.choose_probe, [])
        self.assertRaises(ValueError, model.choose_probe, [0, float("nan")])

    def test_zero_sum_path_calibration(self):
        from hrfgs.calibration import protect_coherent

        a = self.h
        proposal = torch.randn_like(a[1:])
        result = protect_coherent(a, proposal)
        torch.testing.assert_close(result[0], a[0])
        torch.testing.assert_close(result.sum(-1), a.sum(-1))
        w = torch.randn(16, dtype=a.dtype)
        comb = torch.einsum("b,brt->rt", w, result[1:])
        ref = torch.einsum("b,brt->rt", w, a[1:])
        torch.testing.assert_close(comb.sum(-1), ref.sum(-1), rtol=3e-5, atol=3e-5)
        dark = a.clone()
        dark[0].zero_()
        new = protect_coherent(dark, proposal)
        torch.testing.assert_close(new.sum(-1), dark.sum(-1))
        self.assertTrue(new.isfinite().all())

    def test_rotation_preserves_covariance_and_beam_power(self):
        from hrfgs.coherent import rotate_time

        h = torch.randn(5, 100, 124, dtype=torch.complex64)
        h[:, :, :4] = 0
        zero, _ = rotate_time(h, torch.zeros(100, dtype=h.dtype))
        torch.testing.assert_close(h, zero)
        y, cosine = rotate_time(h, torch.randn(100, dtype=h.dtype))
        self.assertTrue(0.94 < float(cosine) < 1.0)
        self.assertTrue(torch.equal(y[:, :, :4], h[:, :, :4]))

        def gram(u):
            a = u.flatten(1).cdouble()
            return a.conj() @ a.T

        torch.testing.assert_close(gram(y), gram(h), rtol=2e-5, atol=2e-4)
        w = torch.randn(5, dtype=h.dtype)

        def cov(a):
            b = torch.einsum("a,art->rt", w, a).cdouble()
            return b @ b.mH

        self.assertLess(float((cov(h) - cov(y)).norm() / cov(h).norm()), 1.0e-6)
        self.assertGreater(float((h.sum(-1) - y.sum(-1)).norm()), 0.001)

    def test_delay_transport_does_not_move_spectral_energy(self):
        from hrfgs.energy import modes, twist, pd

        h = self.h[:5].clone()
        h[1, :, 4:] = 0
        h[2] = 0
        active = (pd(h) > 0).float()
        vec = modes(h, active)
        weights = (0.25 * torch.randn_like(vec.real)).requires_grad_()
        y = twist(h, active, vec, weights)
        self.assertEqual(int((pd(y)[active == 0] > 0).sum()), 0)
        torch.testing.assert_close(y.sum(-1), h.sum(-1), atol=2.0e-5, rtol=2.0e-5)
        torch.testing.assert_close(y @ y.mH, h @ h.mH, atol=2.0e-5, rtol=2.0e-5)
        torch.testing.assert_close(y[1:3], h[1:3])
        self.assertGreater(float((pd(y) - pd(h)).abs().max()), 1.0e-4)
        pd(y).square().mean().backward()
        self.assertTrue(torch.isfinite(weights.grad).all())
        self.assertGreater(float(weights.grad.abs().sum()), 1.0e-6)

    def test_dominant_power_calibration(self):
        from hrfgs.energy import pd, strong

        h = self.h[:3]
        change = torch.tensor([1.25, -2.5, 0.0])
        loading = torch.full((3,), 1.0e-6)
        corrected, reg = strong(h, loading, change, (pd(h) > 0).float())
        ratio = pd(corrected).sum(-1) / pd(h).sum(-1)
        torch.testing.assert_close(10 * ratio.log10(), change, atol=2.0e-5, rtol=2.0e-5)
        torch.testing.assert_close(reg * ratio, loading, atol=1.0e-10, rtol=1.0e-5)
        dot = (h.sum(-1).conj() * corrected.sum(-1)).sum(1).abs()
        den = h.sum(-1).norm(dim=1) * corrected.sum(-1).norm(dim=1)
        torch.testing.assert_close(dot / den, torch.ones_like(dot))
        self.assertTrue((pd(corrected)[pd(h) == 0] == 0).all())

    def test_subcell_initialization_preserves_aperture(self):
        from hrfgs.correlated import Correlated
        from hrfgs.diffuse import factor

        base = Correlated("hybrid").eval()
        sub = Correlated("subcell").eval()
        missing, extra = sub.load_state_dict(base.state_dict(), strict=False)
        self.assertFalse(extra)
        self.assertEqual(set(missing), {"positions", "offset.weight", "offset.bias"})
        h = torch.randn(2, 100, 160, dtype=torch.cfloat)
        g = torch.randn(2, 58)
        x = torch.randn(2, 35, 20, 20)
        params = factor(h)
        with torch.no_grad():
            z = (g, x, h, torch.full((2,), 1.0e-6), *params)
            a, ld = base(*z)
            b, reg = sub(*z)
        torch.testing.assert_close(a, b, atol=1.0e-4, rtol=1.0e-4)
        torch.testing.assert_close(ld, reg)

    def test_lag_scan_and_loading_modes(self):
        h = torch.randn(1, 100, 256, dtype=torch.complex64)
        one = torch.tensor(1.0)
        a = Link(h, one * 2.0e-6, (-140.0, -40.0), one, one, one, one, one)
        quick = SpectrumRenderer(engine="lag")
        for mode in ("learned", "fixed", "strict"):
            quick.loading = mode
            relative = {"learned": 2.0e-6, "fixed": 1.0e-6, "strict": 0.0}[mode]
            self.assertAlmostEqual(float(quick.relative_loading(a)), relative, 10)
            slow = SpectrumRenderer(loading=mode)
            direct = slow.render(a)
            fast = quick.render(a)
            self.assertTrue(torch.equal(direct["h"], fast["h"]))
            self.assertTrue(torch.equal(direct["cbf"], fast["cbf"]))
            torch.testing.assert_close(direct["mvdr_db"], fast["mvdr_db"], rtol=0, atol=0.001)
        # On a full rank example the SVD and the direct inverse agree.
        from hrfgs.heads import cov

        a0 = slow.mvdr[:, ::6000]
        ref = (a0.conj() * torch.linalg.solve(cov(h[0]), a0)).sum(0).real
        db = (-10 * ref.log10()).float()
        torch.testing.assert_close(direct["mvdr_db"].flatten()[::6000], db, rtol=0, atol=1.0e-5)
        h[:, :, 2:] = 0.0
        with self.assertRaises(ArithmeticError):
            quick.render(a)
        quick.loading = "fixed"
        self.assertTrue(quick.render(a)["mvdr_db"].isfinite().all())
        with self.assertRaises(ValueError):
            SpectrumRenderer(engine="invalid")
        with self.assertRaises(ValueError):
            SpectrumRenderer(loading="invalid")

    def test_multi_beam_powers(self):
        t = torch.tensor(1.0)
        link = Link(self.h, t, (-140.0, -40.0), t, t, t, t, t)
        beams = torch.randn(7, 17, dtype=torch.complex64)
        truth = torch.stack([link.response(w).abs().square().sum() for w in beams])
        torch.testing.assert_close(link.powers(beams).float(), truth, rtol=2.0e-6, atol=0.0)
        with self.assertRaises(ValueError):
            link.powers(torch.zeros_like(beams))
        with self.assertRaises(ValueError):
            link.powers(beams[:, :-1])
        with self.assertRaises(ValueError):
            link.powers(beams[0])

    def test_panel(self):
        u = torch.nn.functional.normalize(torch.randn(120, 3), dim=1)
        for pat in ("iso", "tr38901"):
            x = Panel(4, 4, pat, 0.33).factors(u)
            self.assertEqual(tuple(x.shape), (17, 120))
            torch.testing.assert_close(x[0], torch.ones_like(x[0]))
            torch.testing.assert_close(x[1:].abs(), x[1:2].abs().expand_as(x[1:].abs()))
        self.assertRaises(ValueError, Panel, 0, 4)
        self.assertRaises(ValueError, Panel, 4, 4, "unsupported")

    def test_ply_optical_input(self):
        import numpy as np
        from hrfgs.geometry import optical_input

        props = ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        header = (
            "ply\nformat binary_little_endian 1.0\nelement vertex 4\n"
            + "".join(f"property float {p}\n" for p in props)
            + "end_header\n"
        )
        data = np.zeros((4, len(props)), dtype="<f4")
        data[:, :3] = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.float32)
        data[:, 4:7] = -2.0
        data[:, 7] = 1.0  # identity quaternion
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "point_cloud.ply"
            with p.open("wb") as f:
                f.write(header.encode("ascii"))
                f.write(data.tobytes())
            parsed = optical_input(p)
        self.assertEqual(parsed["x"].shape, (4, 3))
        self.assertEqual(parsed["alpha"].shape, (4,))
        self.assertEqual(parsed["normal"].shape, (4, 3))

    def test_demo_end_to_end(self):
        import numpy as np

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            report = demo.run(run_dir, steps=4)
            self.assertIn("iso", report)
            self.assertIn("panel", report)
            self.assertLess(report["panel"]["relative_beam_energy_error"], 2.0e-5)
            for op in ("CBF", "MVDR"):
                self.assertTrue((run_dir / "panel" / op / "renders" / "00001.png").is_file())
                self.assertTrue((run_dir / "panel" / op / "gt" / "00001.png").is_file())
            self.assertTrue((run_dir / "panel" / "compare" / "00001.png").is_file())
            self.assertTrue((run_dir / "iso" / "compare" / "00001.png").is_file())
            from PIL import Image
            with Image.open(run_dir / "panel" / "compare" / "00001.png") as im:
                self.assertGreater(im.width, 1400)
            with np.load(run_dir / "panel" / "response.npz") as z:
                self.assertIn("w", z.files)
                self.assertIn("w_prime", z.files)


if __name__ == "__main__":
    unittest.main()
