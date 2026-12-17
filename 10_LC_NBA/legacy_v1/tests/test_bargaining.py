from importlib import import_module
import numpy as np

m = import_module("10_LC_NBA.method")


def test_scale():
    u = np.array([[0.0, 1, 2], [0.0, 2, 1]])
    p = np.array([0.5, 0.3, 0.2])
    for fixed in [False, True]:

        def g(a):
            return m.weights(a, p, 0.1, fixed, np.ones(2) / 2) @ a

        assert np.allclose(g(u), g(u * np.array([[10], [1]]))) == fixed
    projected = m.project(np.array([0.1, 0.2, 0.7]), 0.25)
    assert np.isclose(projected.sum(), 1.0) and projected[-1] <= 0.25
