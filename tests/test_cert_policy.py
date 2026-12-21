"""CPU tests of paired decisions. No solver, model or held-out split is required."""

import json
import unittest

import numpy as np
from scipy.stats import binomtest

from cert_rsi.policy import METHODS, decide, null_diagnostic, select


def panel(passed=(), risk=(), tokens=100, n=64):
    return [
        {"passed": i in passed, "risk": i in risk, "tokens": tokens, "id": i}
        for i in range(n)
    ]


class PolicyTests(unittest.TestCase):
    def test_fit_cscv_is_specific_to_each_candidate(self):
        old = panel(n=32)
        candidates = {
            "spike": panel(range(7), n=32),
            "steady": panel(range(0, 32, 8), n=32),
        }
        for method in METHODS:
            r = select(method, old, candidates)
            json.dumps(r, allow_nan=False)
            if method == "Base":
                self.assertIsNone(r["choice"])
            elif method in ("CERT-RSI", "No-EValue"):
                self.assertEqual(r["choice"], "steady")
                spike = r["candidates"]["spike"]
                self.assertEqual(spike["in_sample_wins"], 3)
                self.assertEqual(spike["instability"], 0.5)
                self.assertEqual(r["candidates"]["steady"]["instability"], 0.0)
            else:
                self.assertEqual(r["choice"], "spike")
        self.assertIsNone(
            select("CERT-RSI", old, {"spike": candidates["spike"]})["choice"]
        )

    def test_prescreen_and_tie_breaks_match_ablations(self):
        old = panel(n=16)
        choices = {
            "risky": panel(range(14), range(14, 16), n=16),
            "costly": panel(range(14), tokens=126, n=16),
            "b": panel(range(0, 16, 4), tokens=125, n=16),
            "a": panel(range(0, 16, 4), tokens=125, n=16),
        }
        for method in ("CERT-RSI", "No-CSCV", "No-EValue"):
            r = select(method, old, choices)
            self.assertEqual(r["choice"], "a")
            self.assertEqual(r["candidates"]["risky"]["reason"], "fit risk")
            self.assertEqual(r["candidates"]["costly"]["reason"], "fit cost")
        self.assertTrue(decide("Greedy", old, choices["risky"], 3)["accepted"])
        self.assertFalse(decide("Greedy", old, old, 3)["accepted"])
        self.assertFalse(decide("Base", [], [], 3)["accepted"])
        self.assertIsNone(select("Greedy", old, {"tied": old})["choice"])

    def test_exact_sign_corrected_and_fixed_horizon(self):
        old, new = panel(), panel(range(6))
        r = decide("Bonferroni", old, new, 3)
        self.assertEqual(r["p"], 1 / 64)
        self.assertEqual(r["adjusted_p"], 3 / 64)
        self.assertTrue(r["accepted"])
        self.assertFalse(decide("Bonferroni", old, new, 4)["accepted"])
        self.assertEqual(decide("Bonferroni", old, old, 3)["p"], 1.0)
        old = panel(range(6, 9))
        self.assertAlmostEqual(
            decide("Bonferroni", old, new, 5)["p"],
            binomtest(6, 9, 0.5, alternative="greater").pvalue,
        )
        for name in METHODS[2:]:
            with self.assertRaises(ValueError):
                decide(name, old[:63], new[:63], 3)
            with self.assertRaises(ValueError):
                decide(name, old, new[::-1], 3)

    def test_sequential_crossing_and_endpoint_checks(self):
        old, new = panel(range(7, 13)), panel(range(7))
        for method in ("CERT-RSI", "No-CSCV"):
            r = decide(method, old, new, 3)
            json.dumps(r, allow_nan=False)
            self.assertTrue(r["accepted"])
            self.assertEqual(r["evidence"]["first_crossing"], 7)
            self.assertEqual(r["evidence"]["threshold"], 40.0)
            self.assertLessEqual(r["evidence"]["null_crossing_bound"], 0.05 / 3)
            self.assertLess(r["evidence"]["end"], 40.0)
            self.assertAlmostEqual(r["risk_upper"], 1 - (0.05 / 3) ** (1 / 64))
            self.assertFalse(decide(method, panel(range(7, 14)), new, 3)["accepted"])
            self.assertFalse(decide(method, old[::-1], new[::-1], 3)["accepted"])
        self.assertFalse(decide("Bonferroni", old, new, 3)["accepted"])

    def test_risk_uses_paired_new_failures(self):
        old = panel(risk=range(60, 64))
        new = panel(range(15), risk=range(56, 60))
        d = decide("CERT-RSI", old, new, 3)
        self.assertEqual(d["risk_change"], 0.0)
        self.assertEqual(d["risk_added"], 4)
        self.assertTrue(d["crossed"])
        self.assertFalse(d["accepted"])
        self.assertGreater(d["risk_upper"], 0.10)
        self.assertTrue(
            decide("CERT-RSI", old, panel(range(15), risk=range(60, 64)), 3)["accepted"]
        )
        for method in ("Naive Holdout", "No-EValue"):
            self.assertTrue(decide(method, old, new, 3)["accepted"])

    def test_randomization_matches_whole_record_swaps(self):
        old, new = panel(range(15, 21), risk=[50]), panel(range(15), risk=[3, 5])
        rounds, draws, seed = 3, 64, 31
        d = null_diagnostic(old, new, rounds, seed=seed, draws=draws)
        json.dumps(d, allow_nan=False)
        self.assertLessEqual(d["evidence_family_bound"], 0.05)
        rng = np.random.default_rng(seed)
        family = np.zeros(draws, dtype=bool)
        for t in range(rounds):
            swaps = rng.integers(0, 2, size=(draws, 64), dtype=np.int8)
            for i, row in enumerate(swaps):
                left = [
                    o if keep else n for o, n, keep in zip(old, new, row, strict=True)
                ]
                right = [
                    n if keep else o for o, n, keep in zip(old, new, row, strict=True)
                ]
                family[i] |= decide("CERT-RSI", left, right, rounds)["accepted"]
            self.assertEqual(
                float(family.mean()), d["rates"]["CERT-RSI"]["cumulative"][t]
            )
        self.assertEqual(d["rates"]["No-CSCV"], d["rates"]["CERT-RSI"])
        tied = null_diagnostic(old, old, 3)
        self.assertTrue(all(r["family_hits"] == 0 for r in tied["rates"].values()))
