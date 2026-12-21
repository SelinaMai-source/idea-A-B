"""Known-answer checks for task pairing, searcher aggregation and seed inference."""

import json
import unittest
from itertools import product

import numpy as np

from cert_rsi import statistics as st


def panel(n=16):
    return {
        name: {
            policy: {
                "ood": [0] * n,
                "accepted": [False] * 10,
                "regressive": [False] * 10,
            }
            for policy in st.POLICIES
        }
        for name in st.SEARCHERS
    }


class PairedStatistics(unittest.TestCase):
    def test_ties_and_zero_acceptance(self):
        result = st.single(panel(164))
        self.assertFalse(result["passed"])
        self.assertEqual(result["pooled_ci"], [0.0, 0.0])
        self.assertEqual(result["holm_family_size"], 25)
        self.assertEqual(result["n_questions"], 164)
        self.assertIsNone(result["scores"]["AFlow"]["Original"]["regressive_rate"])
        row = result["comparisons"]["AFlow"]["Original"]
        for key in ("ood_p", "regressive_p", "ood_p_holm", "regressive_p_holm"):
            self.assertEqual(row[key], 1.0)
        self.assertIsNone(row["regressive_rate_delta"])
        json.dumps(result, allow_nan=False)

    def test_known_task_and_regression_differences(self):
        data = panel(12)
        for s in st.SEARCHERS:
            for p in st.POLICIES:
                data[s][p]["ood"] = [1] * 12
        data["AFlow"]["Original"]["ood"] = [0] * 12
        who = data["AFlow"]
        who["Original"]["accepted"] = [True] * 10
        who["Original"]["regressive"] = [True] * 9 + [False]
        who[st.TARGET]["accepted"] = [True] * 3 + [False] * 7
        result = st.single(data)
        row = result["comparisons"]["AFlow"]["Original"]
        self.assertEqual(row["ood_delta"], 1.0)
        self.assertEqual(row["ood_p"], 2 / 2**12)
        self.assertEqual(row["ood_p_holm"], 25 * 2 / 2**12)
        self.assertEqual(row["regressive_delta"], -9)
        self.assertEqual(row["regressive_rate_delta"], -0.9)
        self.assertEqual(row["regressive_p"], 2 / 2**9)
        self.assertEqual(row["regressive_p_holm"], 25 * 2 / 2**9)
        self.assertEqual(result["pooled_delta"], 0.25)
        self.assertEqual(result["pooled_ci"], [0.25, 0.25])
        self.assertTrue(result["passed"])

    def test_resampling_keeps_searchers_paired_and_excludes_dgm(self):
        data = panel(500)
        for i, s in enumerate(st.PRIMARY):
            data[s][st.TARGET]["ood"] = [i % 2, 1 - i % 2] * 250
            data[s]["Original"]["ood"] = [1 - i % 2, i % 2] * 250
        data["DGM"][st.TARGET]["ood"] = [1] * 500
        result = st.single(data)
        self.assertEqual(result["pooled_ci"], [0.0, 0.0])
        self.assertFalse(result["passed"])
        self.assertEqual(result["comparisons"]["DGM"]["Original"]["ood_delta"], 1.0)
        bounds = result["comparisons"]["AFlow"]["Original"]["ood_ci"]
        self.assertLess(bounds[0], 0.0)
        self.assertGreater(bounds[1], 0.0)

    def test_bootstrap_equals_direct_vector_resampling(self):
        data = panel(31)
        for s in st.PRIMARY:
            data[s][st.TARGET]["ood"] = [1] * 12 + [0] * 19
        sample = np.asarray(data["AFlow"][st.TARGET]["ood"])
        rng = np.random.default_rng(2026)
        ref = rng.choice(sample, size=(10_000, 31)).mean(axis=1)
        expected = np.quantile(ref, [0.025, 0.975])
        result = st.single(data, seed=2026)
        np.testing.assert_allclose(result["pooled_ci"], expected)
        np.testing.assert_allclose(
            result["comparisons"]["ADAS"]["Original"]["ood_ci"], expected
        )

    def test_sign_flip_and_holm_ties(self):
        for d in ([0, 0, 0], [2, -1, 2], [1, 2, 3, 0], [4, -5, 3, 2]):
            sums = [
                sum(x * y for x, y in zip(d, signs, strict=True))
                for signs in product((-1, 1), repeat=len(d))
            ]
            expected = sum(abs(v) >= abs(sum(d)) for v in sums) / len(sums)
            self.assertEqual(st._sign_flip(d), expected)
        np.testing.assert_allclose(
            st._holm([0.04, 0.01, 0.9, 0.01]), [0.08, 0.04, 0.9, 0.04]
        )

    def test_seed_unit_and_small_sample_limit(self):
        batch = {k: panel(20) for k in ("2026", "42", "123")}
        for k, m in zip(("42", "123", "2026"), (1, 5, 9), strict=True):
            for s in st.PRIMARY:
                batch[k][s][st.TARGET]["ood"] = [1] * m + [0] * (20 - m)
        result = st.multi(batch)
        self.assertEqual(result["seeds"], [42, 123, 2026])
        self.assertEqual(result["pooled_delta"], 0.25)
        self.assertEqual(result["pooled_seed_deltas"], [0.05, 0.25, 0.45])
        self.assertEqual(result["pooled_ci"], [0.05, 0.45])
        self.assertEqual(result["minimum_two_sided_p"], 0.25)
        self.assertEqual(result["pooled_p"], 0.25)
        self.assertEqual(
            result["comparisons"]["TextGrad"]["Original"]["ood_p_holm"], 1.0
        )
        json.dumps(result, allow_nan=False)

    def test_reject_invalid_or_unpaired(self):
        for key, values in (
            ("ood", []),
            ("ood", [2] * 16),
            ("ood", [0] * 15),
            ("accepted", [True] * 9),
            ("regressive", [True] * 10),
        ):
            data = panel()
            data["DGM"]["No-CSCV"][key] = values
            with self.assertRaises(ValueError):
                st.single(data)
        with self.assertRaises(ValueError):
            st.multi({1: panel(), 2: panel(18)})
        with self.assertRaises(ValueError):
            st.multi({1: panel(), "1": panel()})
