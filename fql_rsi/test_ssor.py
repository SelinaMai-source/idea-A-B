import unittest

import numpy as np

if __package__:
    from .ssor import weights
else:
    from ssor import weights


class SelectionTests(unittest.TestCase):
    def test_baselines(self):
        returns = [[-3, -1, 0, -7, -11], [-4, -2, -3, -6, -10]]
        np.testing.assert_array_equal(weights(returns, "Greedy-RSI"), [0, 1, 0, 0, 0])
        np.testing.assert_allclose(weights(returns, "Equal-Weight-RSI"), [0.2] * 5)

    def test_known_rank_one_shrinkage(self):
        # Only the first two candidates fluctuate, with opposite signs.
        # p=4, df=19 gives rho=4/39. The relative inverse eigenvalue in
        # that contrast is 1/36, reducing the raw 2:1 ratio to 109:107.
        returns = [[3, 0, -1, -1, -1], [1, 2, -1, -1, -1]] * 10
        expected = np.array([109, 107, 0, 0, 0]) / 216
        for offset in (0, 2**48):
            result = weights(np.asarray(returns) + offset, "SSOR-RSI")
            np.testing.assert_allclose(result, expected, atol=1e-13)

    def test_invariances(self):
        rng = np.random.default_rng(42)
        returns = rng.normal(size=(60, 5)) * [0.1, 0.2, 1, 0.5, 1]
        transformed = 2.7 * returns + rng.normal(size=(60, 1))
        perm = [4, 1, 2, 0, 3]
        expected = weights(returns, "SSOR-RSI")[perm]
        result = weights(transformed[::-1, perm], "SSOR-RSI")
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_constant_and_tied_advantages(self):
        for returns in ([[2, 1, 0]], [[2, 1, 0], [5, 4, 3]], [[4, 0]]):
            expected = [1] + [0] * (len(returns[0]) - 1)
            np.testing.assert_allclose(weights(returns, "SSOR-RSI"), expected)
        for returns in ([[1, 1]], [[1, 1], [-2, -2]], [[1, 0], [0, 1]]):
            np.testing.assert_allclose(weights(returns, "SSOR-RSI"), [0.5, 0.5])

    def test_simplex_for_small_samples_and_extreme_scales(self):
        for shape in ((1, 1), (2, 5), (8, 5), (50, 5)):
            values = np.random.default_rng(123).uniform(-1, 1, size=shape)
            for scale in (1e-300, 1.0, 1.7e308):
                result = weights(values * scale, "SSOR-RSI")
                self.assertEqual(result.shape, (shape[1],))
                self.assertTrue(np.all(result >= 0))
                self.assertAlmostEqual(result.sum(), 1.0)
                np.testing.assert_allclose(result, weights(values, "SSOR-RSI"), atol=1e-12)

    def test_invalid_input(self):
        for returns in ([], [[]], [1, 2], [[[1]]], [[np.nan]], [[np.inf]], [[1j]]):
            for method in ("SSOR-RSI", "Greedy-RSI", "Equal-Weight-RSI"):
                with self.assertRaises(ValueError):
                    weights(returns, method)
        with self.assertRaises(ValueError):
            weights([[0]], "typo")


if __name__ == "__main__":
    unittest.main()
