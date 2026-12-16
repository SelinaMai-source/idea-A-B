from importlib import import_module
import numpy as np

m = import_module("08_DR_CR.method")


def test_localization():
    values = m.attribution(0.0, np.zeros(3), np.array([1.0, 0.25, 0.5]), -np.ones(3), 3)
    assert np.array_equal(values, [1.0, 3.0, 2.0])
    assert m.attribution(0.0, 0.0, 0.5, -1.0, 10) != 0.5


def test_dr_cancellation():
    for estimate, propensity in [(0.3, 0.5), (1.0, 0.2)]:
        assert np.isclose(estimate + 0.5 * (1 - estimate) / propensity, 1.0)
