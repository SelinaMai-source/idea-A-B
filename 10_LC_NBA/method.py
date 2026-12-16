import numpy as np
import torch
from embodied_shared.core import Adapter, scores_to_tensor
from .env_data import heads, measure


def weights(u, p, eps, corrected, identity):
    offset = eps * np.ptp(u, axis=1) if corrected else eps
    return identity / np.maximum(u @ p - u[:, 0] + offset, 1e-10)


def project(p, limit):
    p = p.copy()
    if p[2] > limit:
        p[:2] *= (1 - limit) / p[:2].sum()
        p[2] = limit
    return p


def run(d, c, corrected, ablated):
    u, freq = heads(d)
    lam = 0.0
    cost = np.array([0.0, 0.0, 1.0])
    adapter = Adapter(1, 3)
    # A fixed rank-one input represents the household-wide distribution.
    x = torch.ones(1)
    ref = torch.log(torch.tensor([0.90, 0.09, 0.01]))
    with torch.no_grad():
        adapter.down.weight.fill_(1 / np.sqrt(2))
    adapter.down.requires_grad_(False)
    for _ in range(c["steps"]):
        logits = adapter(x, ref)
        p = logits.detach().softmax(0).numpy().astype(float)
        g = weights(u, p, c["eps"], corrected, freq if ablated else np.ones(2) / 2) @ u
        grad = g - lam * cost - c["kl"] * (logits - ref).detach().numpy()
        target = (
            torch.softmax(logits.detach() + 0.06 * scores_to_tensor(grad), 0)
            .double()
            .numpy()
        )
        with torch.no_grad():
            adapter.up.weight.add_(
                (scores_to_tensor(np.log(target)) - logits)[:, None]
                * adapter.down(x)[None, :]
            )
        lam = max(0.0, lam + c["dual"] * (p @ cost - c["limit"]))
    return measure(
        d, project(adapter(x, ref).detach().double().softmax(0).numpy(), c["limit"])
    )
