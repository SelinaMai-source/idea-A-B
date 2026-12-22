"""Correctness checks for the offline power calculations."""

import unittest
from fractions import Fraction

import numpy as np

from cert_rsi.power_design import (
    GAMMA, PLANS, WEIGHTS, adverse_limit, decide, evidence, exact_cross, panels, tables,
)
from cert_rsi.power_study import families

PLANS_BY_NAME = {p.name: p for p in PLANS}
PROFILE = {"d": 114 / 1280, "risk": 5 / 1280, "risk_given_loss": 1 / 50}


def run_one(name, values, tested=0, accepted=0, remaining=10):
    sample = tuple(np.array([a]) for a in values)
    args = [np.array([n]) for n in (tested, accepted, remaining)]
    return tuple(v.item() for v in decide(PLANS_BY_NAME[name], sample, *args))


class PowerDesignTests(unittest.TestCase):
    def test_old_threshold_and_sign_are_distinct(self):
        rank, sign, _, legacy = tables()
        self.assertLess(rank[8, 0], legacy)
        self.assertGreaterEqual(rank[9, 0], legacy)
        self.assertEqual(sign[8, 0], 1 / 256)
        self.assertEqual(evidence._finite_boundary(10, 1, 0.05, 64), 149)

    def test_all_e_lond_boundaries(self):
        rank, _, lookup, _ = tables()
        self.assertAlmostEqual(GAMMA.sum(), 1)
        for i, weight in enumerate(WEIGHTS):
            for accepted in range(i + 1):
                cutoff = Fraction(1600, weight * (1 + accepted))
                for w, loss in [(0, 0), (7, 0), (9, 0), (19, 3), (100, 92)]:
                    actual = Fraction(*evidence._ratio(w, loss))
                    self.assertEqual(rank[w, loss] >= lookup[i, accepted], actual >= cutoff)

    def test_calibration_via_independent_exact_counter(self):
        for horizon, level in [(64, 149), (128, 40), (192, 40)]:
            prob = float(evidence.fair_crossing_probability(level, horizon))
            self.assertAlmostEqual(exact_cross(1, 0, horizon, level), prob)
        self.assertAlmostEqual(exact_cross(PROFILE["d"], .05, 192, 40), .36214458, places=7)

    def test_only_opened_blocks_count(self):
        hit = tables()[0][10, 0]
        values = ([0, hit, hit], [1, .0001, .0001], [False, True, True], [0, 0, 0])
        self.assertEqual(run_one("eLOND192", values), (True, True, 2))
        self.assertEqual(run_one("eLOND192-stop", values), (False, False, 1))
        self.assertEqual(run_one("eLOND192", values, remaining=1), (False, False, 1))
        self.assertEqual(run_one("Bonf192", values, remaining=2), (False, False, 0))
        self.assertEqual(run_one("eLOND128", values, remaining=0), (False, False, 0))
        self.assertEqual(run_one("Bonf128", values), (True, True, 2))

    def test_risk_spending_and_delayed_acceptance(self):
        h = tables()[0][10, 0]
        self.assertEqual(adverse_limit(64, 3), 0)
        self.assertGreaterEqual(adverse_limit(128, 3), 1)
        s = ([h, h, h], [0] * 3, [True] * 3, [1, 1, 1])
        self.assertEqual(run_one("eLOND192", s), (True, True, 2))
        self.assertEqual(run_one("E149", s), (True, False, 1))
        self.assertEqual(run_one("Bonf64-original", s), (True, True, 1))

    def test_recycling_depends_on_earlier_deployment(self):
        # Seven straight wins clear 50 but fail 100.
        h = tables()[0][7, 0]
        s = ([h] * 3, [0] * 3, [True] * 3, [0] * 3)
        self.assertEqual(run_one("eLOND128", s, 1, 0), (False, False, 2))
        self.assertEqual(run_one("eLOND128", s, 1, 1), (True, True, 1))
        self.assertEqual(run_one("Spend128", s, 1, 1), (False, False, 2))

    def test_infeasible_effect(self):
        with self.assertRaises(ValueError):
            panels(np.random.default_rng(2), **PROFILE, delta=[.10])

    def test_reproducible_families(self):
        a, b = [families(np.random.default_rng(3), PROFILE, 5, 256) for _ in range(2)]
        self.assertEqual(a, b)
        for r in a.values():
            self.assertLessEqual(r["mean_pairs"], 640)
            self.assertLessEqual(r["fdr"], r["any_false"])
            self.assertAlmostEqual(r["mean_true"], 5 * r["true_per_opportunity"])
