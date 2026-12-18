import unittest

import numpy as np

from .method import RunLength, route


class RegimeTests(unittest.TestCase):
    def test_filter(self):
        filt = RunLength(2)
        for _ in range(10):
            base, _ = filt.update([0, 0])
        prob, u = filt.update([8, -6])
        self.assertGreater(prob, base)
        self.assertAlmostEqual(filt.probs.sum(), 1)
        self.assertTrue(0 <= u <= 1)

    def test_fork_recall_fraction(self):
        centres = [np.zeros(2), np.ones(2) * 7]
        self.assertEqual(route(np.zeros(2), centres, 1, 0.9, 0.2, 0)[0], 0)
        key, f = route(np.ones(2) * 4, centres, 1, 0.9, 0.9, 0)
        self.assertEqual(key, 2)
        self.assertLess(f, route(np.ones(2), centres, 1, 0.2, 0.3, 0)[1])

    def test_native_interface(self):
        from .env_data import PROGRAM

        compile(PROGRAM, "actuation", "exec")
        self.assertIn("actuator_gear", PROGRAM)
