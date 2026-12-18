import unittest

import numpy as np

from .method import assignment, ensemble, select


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0.99] * 10 + [0.3] * 10, [0.84] * 10 + [0.5] * 10])

    def test_audited_branches(self):
        for rev in range(3):
            ix = select(self.p, "full", 2, rev)
            self.assertEqual(len(set(ix)), 2)
            self.assertLess(ix[0], 10)
            self.assertGreaterEqual(ix[1], 10)
            self.assertTrue(
                all(i < 10 for i in select(self.p, "No-FalseNeg-Audit", 2, rev))
            )

    def test_budget(self):
        self.assertRaises(ValueError, select, self.p, "full", 3, 0)
        self.assertEqual(select(self.p, "full", 0, 0), [])
        self.assertEqual(select(self.p, "Fixed-Verifier STaR/ReST", 2, 0), [])

    def test_lower_score_and_sparse_labels(self):
        self.assertTrue(
            np.all(
                assignment(self.p, "full", 1) < assignment(self.p, "No-Pessimism", 1)
            )
        )
        self.assertTrue(
            np.isfinite(ensemble(np.eye(2), np.ones(2), np.eye(2), 7)).all()
        )
