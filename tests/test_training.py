"""Integration with the repository's cover selection and trained models."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

from goodcover import Model, compress, decompress, fit, inspect, quality

ROOT = Path(__file__).resolve().parents[1]
HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_SCIPY = importlib.util.find_spec("scipy") is not None


def low_rank(rows=448, dim=64):
    rng = np.random.default_rng(1234)
    x = rng.normal(size=(rows, 3)) @ rng.normal(size=(3, dim))
    x[:, -1] = 9.0
    return x.astype("f4")


@unittest.skipUnless(HAVE_SCIPY, "optional training dependency")
class TrainingTests(unittest.TestCase):
    def test_high_dimensional_fit_and_validation(self):
        x = low_rank(672, 160).reshape(21, 32, 160)
        model, report = fit(x, standardize=True, seed=42, sample_limit=400)
        self.assertEqual(report["sampled_rows"], 400)
        self.assertEqual(
            report["train_rows"] + report["validation_rows"] + report["test_rows"], 400
        )
        self.assertEqual(report["betti"], report["training"]["final_betti"])
        self.assertTrue(report["training"]["target_met"])
        self.assertLessEqual(report["latent"], 4)
        raw = compress(x, model)
        self.assertLess(len(raw), x.nbytes)
        out = decompress(raw)
        self.assertEqual(x.shape, out.shape)
        self.assertLess(quality(x, out)["relative_l2"], 0.02)
        np.testing.assert_allclose(out[:, :, -1], 9, atol=1e-5)
        self.assertFalse(report["topology_certified"])

    def test_split_and_deduplication(self):
        from atlas_cloud.cloud import split_rows

        x = low_rank(100, 12)
        a, report = fit(x, seed=21, latent=3)
        b, r = fit(np.repeat(x[::-1], 2, axis=0), seed=21, latent=3)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(report["test"], r["test"])
        mask = split_rows(x, 21)
        np.testing.assert_allclose(a.decoder.center, x[mask == 0].astype(float).mean(0), atol=1e-12)
        # Perturb only test rows without changing the sorting key used for the split.
        x[mask == 2, 1:] += 500.0
        c, changed = fit(x, seed=21, latent=3)
        self.assertEqual(a.to_bytes(), c.to_bytes())
        self.assertEqual(report["training"], changed["training"])
        self.assertGreater(changed["test"]["rmse"], report["test"]["rmse"])

    def test_explicit_rank_and_unmet_target(self):
        rng = np.random.default_rng(51)
        x = rng.normal(size=(160, 15))
        model, report = fit(x, target=1e-6, latent=1, charts=5)
        self.assertEqual(model.decoder.latent, 1)
        self.assertFalse(report["training"]["target_met"])
        self.assertTrue(any("target missed" in m for m in report["warnings"]))

    def test_validation_rejects_invalid_arguments(self):
        for args in (
            dict(method="oops"),
            dict(latent=0),
            dict(latent=14),
            dict(sample_limit=11),
            dict(seed=-1),
            dict(target=np.inf),
        ):
            with self.assertRaises(ValueError):
                fit(low_rank(60, 10), **args)
        with self.assertRaisesRegex(ValueError, "distinct"):
            fit(np.ones((120, 4)))

    @unittest.skipUnless(HAVE_TORCH, "optional PyTorch training")
    def test_cae_train_export_and_original_units(self):
        import torch

        raw = low_rank(120, 8).astype(float) * np.arange(1, 9) + 100.0
        state = torch.random.get_rng_state()
        threads = torch.get_num_threads()
        m, r = fit(
            raw,
            method="cae",
            steps=20,
            gate_steps=20,
            hidden=10,
            latent=3,
            charts=6,
            standardize=True,
        )
        self.assertEqual(threads, torch.get_num_threads())
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(r["betti"], r["training"]["final_betti"])
        self.assertEqual(r["method"], "cae")
        self.assertTrue(np.all(m.decoder.center > 75))
        encoded = compress(raw, m, max_error=1e-3)
        self.assertLessEqual(quality(raw, decompress(encoded))["max_abs"], 1e-3)


@unittest.skipUnless(HAVE_TORCH, "optional torch import")
class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch

        torch.set_num_threads(cls.threads)

    def test_all_supplied_checkpoints_agree_with_original_gate(self):
        import torch

        from atlas_cloud.cae import ChartAE

        files = sorted(ROOT.glob("atlas_*/results/**/*.pt"))
        self.assertGreaterEqual(len(files), 6)
        for path in files:
            with self.subTest(name=path.parent.name):
                model = Model.load(path)
                m = Model.from_bytes(model.to_bytes())
                net, meta = ChartAE.load(path)
                x = np.random.default_rng(32).normal(size=(75, m.decoder.dim))
                ids, z = m.encode(x, route="gate")
                with torch.no_grad():
                    a = torch.from_numpy(x).float()
                    center = a.new_tensor(meta.get("center", 0.0))
                    scale = meta.get("scale", 1.0)
                    g, code = net.encode((a - center) / scale)
                    pred = net.decode(g, code) * scale + center
                np.testing.assert_array_equal(g.numpy(), ids)
                np.testing.assert_allclose(z, code.numpy(), rtol=1e-4, atol=3e-6)
                np.testing.assert_allclose(
                    m.decoder.decode(ids, z), pred.numpy(), rtol=1e-4, atol=3e-6
                )
                data = compress(x, m, bits=10, max_error=0.005)
                self.assertEqual(inspect(data).weight_bits, 16)
                self.assertLess(inspect(data).decoder_bytes, len(m.decoder.to_bytes()))
                np.testing.assert_array_equal(decompress(data, m), decompress(data))
                np.testing.assert_allclose(decompress(data), x, atol=0.005, rtol=0)

    def test_optimized_codes_reduce_error_without_retraining(self):
        root = ROOT / "atlas_cloud"
        m = Model.load(root / "results/torus6000/cloud.pt")
        blob = m.to_bytes()
        x = np.loadtxt(root / "torus6000.csv", delimiter=",")[:512]
        scores = {
            route: np.linalg.norm(m.decoder.decode(*m.encode(x, route=route)) - x, axis=1)
            for route in ("gate", "best", "refine")
        }
        self.assertTrue(np.all(scores["best"] <= scores["gate"] + 1e-9))
        self.assertTrue(np.all(scores["refine"] <= scores["best"] + 1e-9))
        self.assertLess(scores["refine"].mean(), scores["gate"].mean())
        self.assertEqual(blob, m.to_bytes())
