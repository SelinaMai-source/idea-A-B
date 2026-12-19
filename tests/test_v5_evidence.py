"""Analytic and finite-sample checks for 11_CERT_RSI, with no model loading."""

import itertools
import json
import unittest
from fractions import Fraction
from importlib import import_module
from pathlib import Path

import numpy as np
import yaml

m = import_module("11_CERT_RSI.method_v5")


class EvidenceTests(unittest.TestCase):
    def test_conditional_mean_and_fair_null(self):
        # At every possible history of length four, integrate the next factor.
        for history in itertools.product((-1, 0, 1), repeat=4):
            previous = m.evidence(history, 3)["end"]
            win = m.evidence((*history, 1), 3)["end"]
            loss = m.evidence((*history, -1), 3)["end"]
            same = m.evidence((*history, 0), 3)["end"]
            self.assertAlmostEqual((win + loss) / 2, previous)
            self.assertAlmostEqual(same, previous)
            self.assertLess(0.4 * win + 0.6 * loss, previous)
        self.assertEqual(m.evidence(np.zeros(128), 3)["end"], 1.0)

    def test_optional_stopping_on_exact_paths(self):
        # Complete enumeration of a symmetric paired null with all observations discordant.
        hits = sum(
            m.evidence(x, 1, revisions=1, alpha=0.05)["crossed"]
            for x in itertools.product((-1, 1), repeat=10)
        )
        self.assertGreater(hits, 0)
        self.assertLessEqual(hits / 2**10, 0.05)

    def test_calibrated_minimum_and_multiplicity(self):
        for edits, expected in ((3, 9), (6, 10)):
            self.assertEqual(m.minimum_wins(edits), expected)
            for maximum in (1.0, 0.5):
                n = m.minimum_wins(edits, max_gain=maximum)
                prev = m.evidence([maximum] * (n - 1), edits)
                next_row = m.evidence([maximum] * n, edits)
                self.assertFalse(prev["crossed"])
                self.assertEqual(next_row["first_crossing"], n)
                self.assertEqual(next_row["threshold"], edits * 3 / 0.05)
                if maximum == 1:
                    self.assertFalse(prev["feasible_count"])
        # Zero differences add neither evidence nor independent wins.
        row = m.evidence([0] * 100 + [1] * 9 + [-1] * 2, 3)
        self.assertEqual(row["first_crossing"], 109)
        self.assertEqual(row["wins"], 9)
        self.assertLess(row["end"], row["threshold"])
        self.assertGreater(row["peak"], row["threshold"])
        self.assertTrue(row["crossed"])
        json.dumps(m.evidence([1] * 2048, 3), allow_nan=False)

    def test_registered_stream_length_and_single_candidate(self):
        spec = yaml.safe_load(Path(m.__file__).with_name("config_v5.yaml").read_text())
        for edits in spec["generations"].values():
            n = 2 * spec["cert_per_round"]
            minimum = m.minimum_wins(
                edits, revisions=len(spec["revisions"]), planned_horizon=n
            )
            self.assertGreaterEqual(n, minimum)
            stream = [0] * (n - minimum) + [1] * minimum
            found = m.evidence(
                stream, edits, revisions=len(spec["revisions"]), planned_horizon=n
            )
            self.assertEqual(found["first_crossing"], n)
        singleton = m.select(np.ones((1, 8)), np.zeros(8), spec["full"])
        self.assertTrue(singleton["eligible"])
        no_gain = m.select(np.zeros((1, 8)), np.zeros(8), spec["full"])
        self.assertFalse(no_gain["eligible"])

    def test_exact_finite_boundary_and_neighbor(self):
        # Verify both the family error bound and minimality at the registered horizon.
        for edits, level, least in ((3, 145, 8), (6, 288, 10)):
            limit = Fraction(1, 60 * edits)
            p = m.fair_crossing_probability(level, 128)
            self.assertLessEqual(p, limit)
            self.assertGreater(m.fair_crossing_probability(level - 1, 128), limit)
            self.assertEqual(m.minimum_wins(edits, planned_horizon=128), least)
            sparse = [0] * (128 - least) + [1] * least
            row = m.evidence(sparse, edits, planned_horizon=128)
            self.assertEqual(row["null_crossing_bound"], float(p))
            self.assertEqual(row["threshold"], level)
            self.assertEqual(row["ville_threshold"], 60 * edits)
            self.assertEqual(row["first_crossing"], 128)
            self.assertEqual(
                m.evidence(sparse[:-1], edits, planned_horizon=128)["threshold"], level
            )
            self.assertFalse(
                m.evidence(sparse[:-1], edits, planned_horizon=128)["crossed"]
            )
        # Eight sparse paired wins suffice here only with the horizon set in advance.
        mode = "CERT-RSI-v5"
        chosen = m.select(np.ones((1, 8)), np.zeros(8), mode)
        diffs = [1] * 8 + [-1] * 2 + [0] * 118
        finite = m.gate(mode, diffs, [0] * 128, 3, chosen, planned_horizon=128)
        ville = m.gate(mode, diffs, [0] * 128, 3, chosen)
        self.assertTrue(finite["accepted"])
        self.assertEqual(finite["first_crossing"], 8)
        self.assertLess(finite["end"], 145)
        self.assertFalse(ville["accepted"])

    def test_finite_dp_matches_exhaustive_paths(self):
        # Independent uncompressed sign enumeration, including hits followed by losses.
        n = 10
        paths = np.asarray(list(itertools.product((-1, 1), repeat=n)))
        values = np.cumprod(
            1 + paths[:, :, None] * np.asarray(m.COEFFICIENTS), axis=1
        ) @ np.asarray(m.WEIGHTS)
        for boundary in (2, 5, 16, 145, 288):
            hits = int((values.max(axis=1) >= boundary).sum())
            self.assertEqual(
                m.fair_crossing_probability(boundary, n), Fraction(hits, 2**n)
            )

    def test_reject_horizon_and_support_drift(self):
        for bad, h in (([1] * 129, 128), ([0.5], 128), ([1], 0), ([1], 2.5)):
            with self.assertRaises(ValueError):
                m.evidence(bad, 3, planned_horizon=h)
        self.assertEqual(m.evidence([0.5], 3)["threshold"], 180)
        self.assertFalse(m.evidence([1], 3, planned_horizon=1)["crossed"])

    def test_cscv_ties_and_separation(self):
        y = np.zeros(12)
        flat = np.ones((3, 12))
        equal = m.select(flat, y, "CERT-RSI-v5")
        self.assertEqual(equal["instability"], 0.5)
        self.assertFalse(equal["stable"])
        self.assertFalse(m.select(flat, np.ones(12), "CERT-RSI-v5")["eligible"])
        # Tied training winners must not receive an index-order advantage.
        partial = np.array([[1, 1, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]])
        self.assertEqual(
            m.cscv(partial, np.zeros(4), 2), m.cscv(partial[::-1], np.zeros(4), 2)
        )
        opposite = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
        self.assertEqual(m.cscv(opposite, np.zeros(4), 2), 1.0)
        distinct = np.vstack((y, 1 - y, y))
        result = m.select(distinct, y, "CERT-RSI-v5", blocks=6)
        self.assertEqual(result["index"], 1)
        self.assertEqual(result["instability"], 0.0)
        self.assertTrue(result["eligible"])

    def test_decision_rules(self):
        y = np.zeros(12)
        fit = np.vstack((1 - y, y, y))
        ambiguous = np.ones_like(fit)

        def decide(mode, delta, change=0, values=fit):
            chosen = m.select(values, y, mode)
            original = chosen.copy()
            result = m.gate(mode, delta, np.full(len(delta), change), 3, chosen)
            self.assertEqual(original, chosen)
            return result["accepted"]

        full = "CERT-RSI-v5"
        self.assertTrue(decide(full, [1] * 9 + [-1] * 2))
        self.assertFalse(decide(full, [1] * 9 + [-1] * 9))
        self.assertFalse(decide(full, [1] * 9, 0.01))
        self.assertFalse(decide(full, [1] * 8))
        self.assertTrue(decide("No-EValue", [1] * 8))
        self.assertFalse(decide("No-EValue", [1] * 9, 0.01))
        self.assertFalse(decide(full, [1] * 9, values=ambiguous))
        self.assertFalse(decide("No-EValue", [1] * 9, values=ambiguous))
        self.assertTrue(decide("No-CSCV", [1] * 9, values=ambiguous))
        self.assertFalse(decide("No-CSCV", [1] * 8, values=ambiguous))
        self.assertTrue(decide("Greedy", [-1] * 9, 0.5))
        self.assertFalse(decide("Greedy", [1] * 9, -0.5, np.zeros_like(fit)))

    def test_invalid_inputs(self):
        for bad in ([], [1.2], [np.inf], [np.nan], [[1, 0]]):
            with self.assertRaises(ValueError):
                m.evidence(bad, 3)
        for bad in (0, -1, 0.1, True):
            with self.assertRaises(ValueError):
                m.minimum_wins(bad)
        x, y = np.ones((3, 4)), np.zeros(4)
        with self.assertRaises(ValueError):
            m.select(x, y, "CERT-RSI-v5", cutoff=0.6)
        with self.assertRaises(ValueError):
            m.cscv(x, y, 3)
        with self.assertRaises(ValueError):
            m.cscv(x, y[:-1])
        chosen = m.select(x, y, "CERT-RSI-v5")
        with self.assertRaises(ValueError):
            m.gate("Greedy", [1], [0], 3, chosen)
        with self.assertRaises(ValueError):
            m.gate("CERT-RSI-v5", [1, 1], [0], 3, chosen)
