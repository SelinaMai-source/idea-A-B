import unittest
import numpy as np
import torch
from suite3.stop import T, CHARGES, FULL, margins, times, offline


class StopTests(unittest.TestCase):
    def test_backward_induction_adapted(self):
        x = torch.ones(60, T, 3, dtype=torch.double)
        x[:, :, 1:] = torch.arange(60 * T * 2).reshape(60, T, 2) % 7
        y = np.arange(60 * T).reshape(-1, T) % 11 == 0
        z = x.clone()
        z[:, 1:] += 7
        a = margins(x, x, y, FULL, 0)
        b = margins(x, z, y, FULL, 0)
        np.testing.assert_array_equal(a[:, :, 0], b[:, :, 0])
        self.assertEqual(times(a).shape, (len(y), len(CHARGES)))
        m, curve = offline(a, y, 17)
        self.assertGreaterEqual(m["dual_gap"], -1e-7)
        self.assertTrue((np.diff(curve) >= -1e-7).all())
