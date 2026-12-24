import unittest
import numpy as np

from replay import FIELDS, Replay, decayed_indices


class ReplayTests(unittest.TestCase):
    def test_recent_sampling(self):
        rng = np.random.default_rng(42)
        indices = decayed_indices(rng, 8, 200000, half_life=2)
        counts = np.bincount(indices, minlength=8)
        self.assertEqual(len(counts), 8)
        np.testing.assert_allclose(counts[2:] / counts[:-2], 2, atol=0.08)
        self.assertTrue((decayed_indices(rng, 1, 128, half_life=500) == 0).all())

    def test_split_and_mask(self):
        rng = np.random.default_rng(42)
        offline = {key: np.zeros(40, np.float32) for key in FIELDS}
        replay = Replay(offline, 4)
        for i in range(4):
            replay.add(1, 1, 1, i == 3, 2)
        np.testing.assert_array_equal(replay.online["masks"], [1, 1, 1, 0])
        for half_life in (None, 0.1, 200):
            batch = replay.sample(rng, 256, True, half_life)
            self.assertEqual(batch["rewards"].sum(), 128)
            self.assertEqual(batch["next_observations"].sum(), 256)
        batch = replay.sample(rng, 40000, False)
        self.assertAlmostEqual(batch["rewards"].mean(), 4 / 44, delta=0.01)
        with self.assertRaises(ValueError):
            replay.sample(rng, 33, True)


if __name__ == "__main__":
    unittest.main()
