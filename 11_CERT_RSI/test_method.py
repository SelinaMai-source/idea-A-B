import unittest

import numpy as np

from .method import accept, evidence, instability


class CertificateTests(unittest.TestCase):
    def test_valid_increments(self):
        self.assertRaises(ValueError, evidence, [1.01])
        self.assertRaises(ValueError, evidence, [np.nan])
        self.assertRaises(ValueError, evidence, [])
        self.assertTrue(np.allclose(evidence([0, 0]), 1))
        # Conditional expectation under a fair null, at every prefix of length one.
        self.assertAlmostEqual((evidence([1])[0] + evidence([-1])[0]) / 2, 1)

    def test_symmetric_holdout(self):
        self.assertEqual(instability([[1, 0]] * 4, 4), 0)
        self.assertEqual(instability([[1, 0], [0, 1]], 2), 1)
        self.assertRaises(ValueError, instability, [[1, 0]] * 4, 3)

    def test_joint_certificate_and_ablations(self):
        with_gain = np.ones(16)

        def eligible(x=with_gain, h=-1, p=0.2, name="full"):
            return accept(x, np.full(len(x), h), p, 6, 0, name)

        self.assertTrue(eligible())
        self.assertFalse(eligible(h=0))
        self.assertFalse(eligible(p=0.6))
        self.assertTrue(eligible(p=0.6, name="No-CSCV"))
        self.assertFalse(eligible(x=[0.01] * 16))
        self.assertTrue(eligible(x=[0.01] * 16, name="No-EValue"))
        self.assertFalse(eligible(x=[-1] * 16, name="No-EValue"))
