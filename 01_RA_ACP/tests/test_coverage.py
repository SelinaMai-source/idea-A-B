from importlib import import_module
import numpy as np

m = import_module("01_RA_ACP.method")


def test_direction():
    values = np.arange(101) / 100
    losses = [m.pinball(q, values, 0.9).mean() for q in values]
    assert abs(values[np.argmin(losses)] - 0.9) < 1e-10
    assert m.quantile(np.arange(3), 0.1) == 1


def test_change():
    w = m.share(np.array([1.0, 0]), np.array([1e4, 2.0]), 10, 1.0)
    assert np.allclose(w, 0.5) and w.sum() == 1
