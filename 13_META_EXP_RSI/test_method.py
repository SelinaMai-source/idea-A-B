import unittest

import numpy as np

from . import env_data as e
from .method import Selector


class ResetTests(unittest.TestCase):
    def test_no_layout_overlap(self):
        layouts = e.TRAIN + e.VALID + e.DEV + e.TRANSFER
        self.assertEqual(len(set(layouts)), len(layouts))
        for name in layouts:
            if name.startswith("MiniGrid"):
                self.assertEqual(e.gym.spec(name).id, name)
            else:
                self.assertIn(name, e.cook.LAYOUTS)

    def test_cost_changes_sampling(self):
        a, b = Selector(3, 0), Selector(3, 0)
        for s, m in [(a, "full"), (b, "No-Reset-Cost")]:
            s.update(1, 0.2, 0.9, 0.1, 2, m)
            self.assertAlmostEqual(s.distribution(m, None).sum(), 1)
        self.assertLess(
            a.distribution("full", None)[1], b.distribution("No-Reset-Cost", None)[1]
        )

    def test_controls(self):
        s = Selector(3, 0)
        s.update(0, 0.2, 0.1, 1.3, 2, "Fixed-Phi")
        self.assertEqual(s.step, 0.4)
        self.assertEqual(s.pressure, 1)
        self.assertEqual(np.argmax(s.distribution("PAIRED", None)), 0)
        self.assertEqual(np.argmin(s.distribution("PLR", None)), 0)
