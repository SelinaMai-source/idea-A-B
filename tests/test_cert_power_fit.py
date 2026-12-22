"""CPU-only checks for the exploratory paired-bootstrap fit screen."""

import itertools
import unittest

import numpy as np

from cert_rsi.power_fit import bootstrap_table, select_fit


class FitBootstrapTests(unittest.TestCase):
    def test_all_ordered_resamples_match_table(self):
        for n in range(1, 5):
            table = bootstrap_table(n)
            for wins in range(n + 1):
                for losses in range(n + 1 - wins):
                    pairs = [1] * wins + [-1] * losses + [0] * (n - wins - losses)
                    gains = [sum(x) for x in itertools.product(pairs, repeat=n)]
                    score = sum((x > 0) + 0.5 * (x == 0) for x in gains) / n**n
                    self.assertAlmostEqual(table[wins, losses], score)

    def test_one_net_win_depends_on_discordance(self):
        for n in (24, 64):
            table = bootstrap_table(n)
            self.assertAlmostEqual(table[1, 0], 1 - 0.5 * (1 - 1 / n) ** n)
            self.assertEqual(table[0, 0], 0.5)
            self.assertEqual(table[2, 2], 0.5)
            self.assertAlmostEqual(table[1, 0] + table[0, 1], 1.0)
            self.assertTrue(np.isnan(table[n, 1]))
            self.assertFalse(table.flags.writeable)
            self.assertEqual(select_fit({"single": [1] + [0] * (n - 1)}), "single")
            self.assertIsNone(select_fit({"mixed": [1, 1, -1] + [0] * (n - 3)}))
            self.assertIsNone(select_fit({"flat": [0] * n, "losing": [-1] * n}))

    def test_stable_selection_and_abstention(self):
        self.assertIsNone(select_fit({}))
        changes = {"x": [1, 0, 0, 0], "z": [1, 1, 0, 0], "y": [0, 0, 1, 1]}
        self.assertEqual(select_fit(changes), "y")
        self.assertEqual(select_fit(dict(reversed(changes.items()))), "y")

    def test_reject_malformed_inputs(self):
        for n in (True, 0, 2.5):
            with self.assertRaises(ValueError):
                bootstrap_table(n)
        for bad in ([], [0, 2], [[0]], [1, 0, 1]):
            with self.assertRaises(ValueError):
                select_fit({"a": [1, 0], "b": bad})
