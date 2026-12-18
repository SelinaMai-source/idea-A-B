import unittest

from .method import redundancy, select


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"failure": x, "tokens": 8, "ms": 5, "gain": 0.14}
            for x in ([0, 1], [0, 1], [1, 0])
        ]

    def test_redundancy(self):
        self.assertEqual(redundancy([1, 1], [1, 1]), 1)
        self.assertEqual(redundancy([0, 1], [1, 0]), 0)
        self.assertEqual(len(select(self.rows, "full", 0, 24, 15)), 2)
        self.assertEqual(len(select(self.rows, "No-Correlation-Penalty", 0, 24, 15)), 3)

    def test_limits(self):
        self.assertEqual(select(self.rows, "full", 0, 7, 15), [])
        self.assertEqual(select(self.rows, "full", 0, 24, 4), [])
        self.assertEqual(len(select(self.rows, "No-Latency-Budget", 0, 24, 4)), 2)

    def test_discard_harm(self):
        for r in self.rows:
            r["gain"] = 0
        self.assertEqual(select(self.rows, "full", 0, 24, 15), [])
