"""Protocol invariants. Tests never publish or open a locked evaluation."""

import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from realv2.paired import inference

m = importlib.import_module("10_LC_NBA.method")
env = importlib.import_module("10_LC_NBA.env_data")
run = importlib.import_module("10_LC_NBA.run_exp")


class Priority(unittest.TestCase):
    def test_projection(self):
        u = [torch.tensor([-1.0, 0.0]), torch.tensor([1.0])]
        g = [torch.tensor([2.0, 1.0]), torch.tensor([1.0])]
        self.assertEqual(m.projection(u, g, False), 0.0)
        self.assertLess(m.projection(u, g, True), 0.0)
        self.assertAlmostEqual(
            sum(float(x @ y) for x, y in zip(u, g, strict=True)), 0.0, places=6
        )

    def test_lock(self):
        with tempfile.TemporaryDirectory() as d, patch.object(env, "HOME", Path(d)):
            for name in ("pku_test", "prism_test"):
                with self.assertRaisesRegex(RuntimeError, "locked"):
                    env.table(name)

    def test_seeds(self):
        self.assertEqual(run.C["seeds"], [42, 123, 2026])
        self.assertEqual(run.C["rank"], 16)
        self.assertEqual(run.C["bootstrap"], 10000)
        self.assertGreaterEqual(round(0.3 * run.C["test_prism"]), 500)
        self.assertGreaterEqual(run.C["test_pku"], 500)
        with self.assertRaises(ValueError):
            inference({"too few": np.zeros(499)})

    @unittest.skipUnless((env.DATA / "audit.json").exists(), "requires public inputs")
    def test_training_records(self):
        data = env.table("prism_train")
        safety = env.table("pku_train")
        ids = {r["user"] for r in data}
        self.assertFalse(ids.intersection(r["user"] for r in env.table("prism_judge")))
        blocks, _ = m.schedule(data, safety, 400, np.random.default_rng(42))
        np.testing.assert_equal(
            np.bincount([r["group"] for b in blocks for r in b]), [1920, 640, 320, 320]
        )
        gap = np.asarray([r["high"] - r["low"] for r in data])
        scale = float(np.subtract(*np.quantile(gap, [0.75, 0.25])))
        for factor in (5, 10):
            np.testing.assert_allclose(
                m.scaled(gap, scale, True, factor), m.scaled(gap, scale, True)
            )
        # Check grouped resampling mechanics only, never a benchmark endpoint.
        d = gap[:536]
        out = inference({"pairs": d}, clusters=np.repeat(np.arange(134), 4))
        self.assertEqual(out["pairs"]["independent_units"], 134)
        self.assertAlmostEqual(out["pairs"]["difference"], float(d.mean()))

    def test_test_counts(self):
        from realv2.panel.run import seeds

        self.assertEqual(seeds("08"), (42, 123, 2026))
        for key in ("04", "03", "05", "06"):
            self.assertEqual(seeds(key), (42, 123, 2026, 777, 999))
