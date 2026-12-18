"""Anytime evidence from bounded paired observations and symmetric block stability."""

from itertools import combinations

import numpy as np


def evidence(delta):
    x = np.asarray(delta, float)
    if x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all() or np.max(abs(x)) > 1:
        raise ValueError("bounded paired increments required")
    # Under conditional mean <= 0 each nonnegative factor has conditional expectation <= 1.
    factors = 1 + np.outer(x, [0.25, 0.55, 0.85])
    return np.cumprod(factors, axis=0).mean(1)


def instability(scores, blocks):
    x = np.asarray(scores)
    if blocks % 2 or len(x) < blocks or x.shape[1] < 2:
        raise ValueError("insufficient partitions")
    folds = np.array_split(np.arange(len(x)), blocks)
    bad = []
    for group in combinations(range(blocks), blocks // 2):
        a = np.concatenate([folds[i] for i in group])
        b = np.setdiff1d(np.arange(len(x)), a)
        picked = int(np.argmax(x[a].mean(0)))
        held = x[b].mean(0)
        bad.append(float(held[picked] <= np.median(held)))
    return float(np.mean(bad))


def accept(delta, safety, pbo, k, rev, name):
    threshold = 20 * k * 3
    path = evidence(delta)
    return bool(
        np.mean(delta) > 0
        and np.mean(safety) < 0
        and (name == "No-CSCV" or pbo < [0.5, 0.33, 0.5][rev])
        and (name == "No-EValue" or path[-1] >= threshold)
    )
