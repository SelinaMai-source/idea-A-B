"""Fit-only paired bootstrap screen for the CPU power study.

This score ranks candidate edits before any certification tasks are spent.
It is a descriptive resampling probability, without a Type-I error guarantee.
"""

from functools import lru_cache

import numpy as np
from scipy.stats import binom

BOOTSTRAP_CUTOFF = 0.80


@lru_cache(maxsize=8, typed=True)
def bootstrap_table(n):
    """Return P(gain > 0) + P(gain = 0)/2 for n paired draws with replacement.

    Index by observed (wins, losses). The bootstrap discordance count D has
    law Bin(n, (wins+losses)/n). Given D, the bootstrap win count has law
    Bin(D, wins/(wins+losses)). Summing over D integrates the multinomial
    distribution exactly up to floating-point error, without random draws.
    Impossible count pairs have NaN scores.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("fit size must be a positive integer")
    n = int(n)
    scores = np.full((n + 1, n + 1), np.nan)
    w, loss = np.tril_indices(n + 1, k=-1)
    valid = w + loss <= n
    w, loss = w[valid], loss[valid]
    d = np.arange(n + 1)
    q = (w / (w + loss))[:, None]
    win = binom.sf(d // 2, d, q)
    tie = binom.pmf(d // 2, d, q) * (d % 2 == 0)
    weights = binom.pmf(d, n, ((w + loss) / n)[:, None])
    score = (weights * (win + 0.5 * tie)).sum(axis=1).clip(0, 1)
    scores[w, loss] = score
    scores[loss, w] = 1 - score
    diag = np.arange(n // 2 + 1)
    scores[diag, diag] = 0.5
    scores.setflags(write=False)
    return scores


def select_fit(deltas):
    """Return one edit ID or None for an aligned mapping of paired fit deltas.

    Each entry contains candidate pass minus incumbent pass, in common task
    order. Break score ties by greater net gain, then lexicographic ID.
    """
    table = None
    choices = []
    for key, values in deltas.items():
        if not isinstance(key, str):
            raise TypeError("expected a string edit ID")
        x = np.asarray(values)
        if x.ndim != 1 or not x.size or not np.isin(x, (-1, 0, 1)).all():
            raise ValueError("expected paired fit differences in {-1, 0, 1}")
        if table is None:
            table = bootstrap_table(x.size)
        elif x.size != table.shape[0] - 1:
            raise ValueError("unequal fit panel lengths")
        wins, losses = np.count_nonzero(x > 0), np.count_nonzero(x < 0)
        score = table[wins, losses]
        if wins > losses and score >= BOOTSTRAP_CUTOFF:
            choices.append((-score, losses - wins, key))
    return min(choices)[2] if choices else None
