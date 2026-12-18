import unittest
import torch
from suite3.align import precondition


class MetricTest(unittest.TestCase):
    def test_adam_reverses_sign(self):
        # Raw dot is positive. The actual proposed step conflicts.
        a, b, v = [torch.tensor(z) for z in [(2.0, -1.0), (1.0, 1.0), (100.0, 0.04)]]
        self.assertGreater(a @ b, 0)
        u, _, d = precondition([a], [b], [v], True)
        self.assertTrue(d["trigger"])
        self.assertAlmostEqual(float(b @ u[0]), 0, places=5)
        u, _, d = precondition([a], [b], [v], False)
        self.assertFalse(d["trigger"])
        self.assertLess(b @ u[0], 0)

    def test_guard_residual_momentum(self):
        a = torch.tensor([1.0, 2.0])
        u, _, d = precondition([a], [a], [torch.ones(2)], True, [-2 * a])
        self.assertFalse(d["trigger"])
        self.assertGreater(float(a @ u[0]), 0)
