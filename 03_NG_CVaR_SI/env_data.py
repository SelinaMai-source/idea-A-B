import numpy as np
import torch
from embodied_shared.core import task_context, scores_to_tensor


def observations(split, seed, corrupt):
    d = task_context(split, seed)
    n = len(d["p"])
    rng = np.random.default_rng(seed)
    hazard = rng.permutation(n) < round(0.05 * n)
    confidence = d["confidence"]
    x = np.c_[np.ones(n), confidence, d["uncertainty"], hazard]
    reference = np.c_[0.45 + 0.15 * d["uncertainty"], confidence]
    rewards = np.c_[
        0.3 + 0.15 * confidence, np.where(hazard, -5.0, 0.55 + 0.45 * confidence)
    ]
    observed = rewards.copy()
    noise = rng.permutation(n) < round(0.3 * n)
    if corrupt:
        observed[noise, rng.integers(2, size=noise.sum())] -= rng.uniform(
            2, 5, noise.sum()
        )
    return tuple(map(scores_to_tensor, (x, reference, rewards, observed)))


def build(seed, split, hard, params):
    return dict(
        train=observations("train", seed + 1, hard), ev=observations(split, seed, False)
    )


def lower_tail(values, weights, alpha):
    assert 0 < alpha <= 1
    idx = torch.argsort(values)
    w = weights[idx] / weights.sum()
    mass = torch.minimum(w, (alpha - w.cumsum(0) + w).clamp(min=0))
    return (values[idx] * mass).sum() / alpha


def evaluate(d, adapter, c):
    x, ref, truth, _ = d["ev"]
    p = adapter(x, ref).detach().softmax(1)
    prior = ref.softmax(1)
    return dict(
        cvar_05=lower_tail(truth.flatten(), p.flatten(), c["alpha"]),
        incident_rate=(p * (truth < 0)).sum(1).mean(),
        retention=1 - 0.5 * (p - prior).abs().sum(1).mean(),
    )
