from importlib import import_module
import torch

m = import_module("04_BASC.method")


def test_inverse_hvp():
    h = torch.ones(2, dtype=torch.double, requires_grad=True)
    A = torch.diag(torch.tensor([-2.0, -2.5], dtype=torch.double))
    grad = torch.autograd.grad(h @ A @ h / 2, h, create_graph=True)[0]
    result = m.neumann(grad, h, torch.ones_like(h), 0.4)
    exact = torch.linalg.solve(A, torch.ones_like(h))
    assert torch.max(abs(result - exact)) <= 0.00400001


def test_total_derivative():
    c = dict(rho=0.45, eta=1.0, limit=0.25)

    def f(p):
        return m.payoff(p, m.follower(0.2, p, 0.45, 1), 0.7)

    numerical = (f(0.40001) - f(0.39999)) / 2e-5
    assert abs(m.stack_gradient(0.4, 0.2, 0.7, 0, c, True, False) - numerical) < 0.002
