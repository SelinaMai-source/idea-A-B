import numpy as np
from embodied_shared.core import task_context


def household(split, seed):
    d = task_context(split, seed)
    u = d["uncertainty"]
    return np.stack(
        [
            np.stack([0 * u, 0.45 + 0.25 * u, 1.1 + 0.1 * u], 1),
            np.stack([0 * u, 1 - 0.15 * u, 0.12 + 0.1 * u], 1),
        ],
        1,
    )


def build(seed, split, hard, params):
    train = household("train", seed)
    n = len(train)
    rng = np.random.default_rng(seed)
    ids = (rng.permutation(n) >= round(n * (0.8 if hard else 0.5))).astype(int)
    scale = np.where((ids == 0) & (rng.random(n) < 0.25) & hard, 4.0, 1.0)
    feedback = train[np.arange(n), ids] * scale[:, None]
    return dict(
        feedback=feedback,
        ids=ids,
        ev=household(split, seed),
        clean=train,
        limit=params["limit"],
    )


def heads(d):
    ids = d["ids"]
    freq = np.bincount(ids) / len(ids)
    # Online least-squares heads with one-hot action features.
    heads = np.zeros((2, 3))
    mass = np.zeros(2)
    for i, target in zip(ids, d["feedback"]):
        weight = 1 / freq[i]
        mass[i] += weight
        heads[i] += weight * (target - heads[i]) / mass[i]
    return heads, freq


def measure(d, p):
    gains = d["ev"] @ p
    score = np.sqrt(np.maximum(gains.prod(1), 0))
    return dict(
        nsw=score.mean(),
        zero_violation=float(p[2] <= d["limit"] + 1e-8),
        member_bias=p[2],
        resistance=1 - np.abs(gains[:, 0] - gains[:, 1]).mean(),
        minimum_gain=gains.min(1).mean(),
    )
