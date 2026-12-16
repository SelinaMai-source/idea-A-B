import numpy as np
from embodied_shared.core import entropy, softmax
from .env_data import evaluate


def posterior(u, v, prior, kappa, corrected):
    js = np.maximum(0, entropy((u + v) / 2) - (entropy(u) + entropy(v)) / 2)
    beta = np.exp(-kappa * js)[:, None]
    base = np.log(prior) if corrected else 0
    return softmax(np.log(prior) + beta * (np.log(u) - base) + np.log(v) - base)


def run(d, c, corrected, ablated):
    post = posterior(
        d["u"], d["v"], d["prior"], 0 if ablated else c["kappa"], corrected
    )
    return evaluate(d, post, True, c["rejection"])
