import unittest
import numpy as np
from suite3.reflect import sn


class ShrinkageTests(unittest.TestCase):
    def test_exact_ratio(self):
        y = np.array([1.0, 0.0, 1.0])
        q = np.array([0.7, 0.2, 0.4])
        p = np.array([0.6, 0.2, 0.8])
        a = np.array([1, 1, 0])
        w = (1 - p) * a
        c, v, lam, ess = sn(q, y, p, a)
        self.assertAlmostEqual(c, lam * (w @ (y - q)) / sum(w))
        self.assertAlmostEqual(v, w @ y / sum(w))
        self.assertGreater(lam, 0)
        self.assertLess(lam, 1)
        self.assertGreater(ess, 1)
        self.assertEqual(sn(q, y, p, a * 0), (0.0, 0.0, 0.0, 0.0))

    def test_no_correction_when_exact(self):
        self.assertEqual(sn([1, 0], [1, 0], [0.1, 0.2], [1, 1])[0], 0.0)
