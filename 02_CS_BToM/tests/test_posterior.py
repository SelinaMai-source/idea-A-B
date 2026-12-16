from importlib import import_module
import numpy as np

m = import_module("02_CS_BToM.method")


def test_posterior():
    u = np.array([[0.99, 0.01]])
    v = u[:, ::-1]
    prior = np.ones(2) / 2
    p = m.posterior(u, v, prior, 1000, False)
    assert np.allclose(p, v) and np.allclose(p.sum(1), 1.0)
    assert np.allclose(m.posterior(u, v, prior, 0, False), 0.5)
