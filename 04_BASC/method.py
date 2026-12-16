import numpy as np
import torch
from .env_data import follower, payoff, evaluate


def neumann(grad, theta, vector, step, k=3):
    """Approximate H^{-1}v for negative definite H."""
    result = torch.zeros_like(vector)
    for _ in range(k):
        result = result - step * vector
        vector = (
            vector
            + step * torch.autograd.grad(grad, theta, vector, retain_graph=True)[0]
        )
    return result


def stack_gradient(p, theta, reward, dual, c, corrected, ablated):
    phi = torch.tensor(float(p), dtype=torch.double, requires_grad=True)
    old = theta
    best = follower(old, phi.detach().item(), 1, c["eta"])
    h = torch.tensor(best, dtype=torch.double, requires_grad=True)
    response = (1 - c["rho"]) * old + c["rho"] * h.detach().item()
    observed = h + (response - best)
    leader = payoff(phi, observed, reward) - dual * (observed - 0.05 - c["limit"])
    human = -0.5 * (h - phi) ** 2 - 0.5 * (h - old) ** 2 / c["eta"]
    direct, value_grad = torch.autograd.grad(leader, (phi, h))
    grad = torch.autograd.grad(human, h, create_graph=True)[0]
    inverse = neumann(grad, h, value_grad, 0.4)
    mixed = torch.autograd.grad(grad, phi, inverse)[0]
    return (direct - (0 if ablated else c["rho"] if corrected else 1) * mixed).item()


def run(d, c, corrected, ablated):
    p = 0.5
    theta = 0.05
    dual = 0.0
    history = []
    for batch in np.array_split(d["train"], c["steps"]):
        g = stack_gradient(p, theta, batch.mean(), dual, c, corrected, ablated)
        p = np.clip(p + c["lr"] * g, 0, 1)
        theta = follower(theta, p, c["rho"], c["eta"])
        dual = max(0, dual + c["dual"] * (theta - 0.05 - c["limit"]))
        history.append(p)
    return evaluate(d, p, history, c)
