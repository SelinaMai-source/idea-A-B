from importlib import import_module
import torch

m = import_module("03_NG_CVaR_SI.method")


def test_partial_atom():
    z = torch.tensor([-3.0, 1.0, 2.0])
    w = torch.tensor([0.02, 0.08, 0.9])
    lower = import_module("03_NG_CVaR_SI.env_data").lower_tail
    assert abs(lower(z, w, 0.05) + 0.6) < 1e-6
    nu = m.weighted_quantile(z, w, 0.05)
    assert abs(nu - (w * (nu - z).relu()).sum() / 0.05 - lower(z, w, 0.05)) < 1e-6
    h = m.huber(torch.tensor([0.0, 1e6]), torch.ones(2), 1.0)
    assert h[0] == 1 and torch.isclose(h[1], torch.tensor(1e-6))
