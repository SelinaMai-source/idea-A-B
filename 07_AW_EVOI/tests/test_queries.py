from importlib import import_module
import numpy as np

m = import_module("07_AW_EVOI.method")


def test_perfect_and_uninformative():
    b = np.array([0.3, 0.7])
    assert np.isclose(m.evoi(b, np.eye(2)), 0.3)
    assert m.evoi(b, np.ones((2, 1))) == 0
    assert np.isclose(m.tree_gain(b, np.eye(2), [1, 1, 1], 0), 0.3)
