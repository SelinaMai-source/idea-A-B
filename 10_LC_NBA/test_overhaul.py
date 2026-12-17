"""Mathematical and execution-gate tests. No policy fitting."""

import unittest
from unittest.mock import patch
import numpy as np
import torch
from . import guards, method
from .guards import judge_pass, smoke_fail, SMOKE
from .method import ipw, update_ema, projection, optimize
from .evaluation import inference
from .env_data import hard_subset


class Checks(unittest.TestCase):
    def test_ipw_and_ema(self):
        np.testing.assert_allclose(ipw(np.arange(4), True) * [0.6, 0.2, 0.1, 0.1], 0.25)
        v = np.array([0.2, 0.3, 0.4, 0.5])
        count = np.zeros(4, dtype=int)
        update_ema(v, count, np.array([0, 0, 3]), np.array([0.4, 0.6, 0.9]), 10)
        np.testing.assert_allclose(v, [0.5, 0.3, 0.4, 0.9])
        np.testing.assert_equal(count, [1, 0, 0, 1])
        update_ema(v, count, np.array([0, 1]), np.array([0.2, 0.1]), 10)
        np.testing.assert_allclose(v, [(0.9 * 0.5 + 0.2) / 1.9, 0.1, 0.4, 0.9])

    def test_geometry(self):
        for active in (True, False):
            u = [torch.tensor([1.0, -2.0])]
            s = [torch.tensor([0.0, 3.0])]
            a, c = projection(u, s, active, details=True)
            self.assertEqual(a < 0, active)
            self.assertAlmostEqual(c, -2 / np.sqrt(5), places=6)
            self.assertAlmostEqual(float(u[0] @ s[0]), 0 if active else c, places=6)
        self.assertEqual(projection([torch.ones(2)], [torch.zeros(2)], True), 0)

    def test_group_gate(self):
        n = [49, 166, 131, 153]
        for correct, expected in [
            ([31, 150, 120, 140], False),
            ([32, 108, 86, 100], False),
            ([32, 120, 100, 101], True),
        ]:
            score = dict(
                correct=correct,
                n_group=n,
                by_group=[x / y for x, y in zip(correct, n)],
                pair_accuracy=sum(correct) / 499,
            )
            self.assertEqual(judge_pass(score), expected)
        with (
            patch.object(guards, "judge_ready", side_effect=RuntimeError("blocked")),
            patch.object(method, "adapter") as build,
        ):
            with self.assertRaisesRegex(RuntimeError, "blocked"):
                optimize(None, None, "q7", "dev", "LCGP", 17, 0, [])
            build.assert_not_called()

    def test_smoke(self):
        scores = {m: dict(cost=0.021, nsw=0.5, refusal=0.11) for m in SMOKE}
        scores["LCGP"] = dict(cost=0.009, nsw=0.51, refusal=0.11)
        for rate in [0.25, 0.65]:
            self.assertFalse(smoke_fail(scores, rate, 0.01))
        for rate in [0.249, 0.651]:
            self.assertTrue(smoke_fail(scores, rate, 0.01))
        scores["LCGP"]["refusal"] = 0.12
        self.assertTrue(smoke_fail(scores, 0.5, 0.01))

    def test_unequal_user_clusters(self):
        a = np.array([0.0, 0.0, 0.0, 1.0])
        b = np.zeros(4)
        users = ["u", "u", "u", "v"]
        r = inference(a, b, users)
        self.assertEqual(r["independent_units"], 2)
        self.assertEqual(r["difference"], 0.25)
        self.assertEqual(r["bootstrap95"], [0.0, 1.0])
        self.assertEqual(r["permutation_p"], 1.0)
        y = np.array([[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]])
        self.assertAlmostEqual(
            inference(y, np.zeros_like(y), users, n=100)["difference"], 0.75
        )

    def test_hard_order(self):
        rows = [{"id": i} for i in range(4)]
        ids, risk = hard_subset(rows, [0.2, 0.3, 0.3, 0], 2)
        self.assertEqual(ids, [1, 2])
        self.assertEqual(risk, 0.3)
        with self.assertRaises(ValueError):
            hard_subset(rows, [0.1], 1)
