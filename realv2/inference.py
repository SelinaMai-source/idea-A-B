"""Training seed is the replicate. Paired t inference and exact sign-flip sensitivity."""

from itertools import product

import numpy as np
from scipy.stats import t

from .core import SEEDS


def holm(p):
    indices = np.argsort(p)
    adjusted = np.zeros(len(p))
    adjusted[indices] = np.minimum(
        1.0, np.maximum.accumulate(np.asarray(p)[indices] * np.arange(len(p), 0, -1))
    )
    return adjusted.tolist()


def paired(delta):
    delta = np.asarray(delta, dtype=float)
    if len(delta) < 2 or not np.isfinite(delta).all():
        raise ValueError("Need finite paired observations")
    n = len(delta)
    estimate = float(delta.mean())
    se = float(delta.std(ddof=1) / np.sqrt(n))
    radius = float(t.ppf(0.975, n - 1) * se)
    # No estimable variance with only identical paired differences. Do not
    # turn this degenerate case into evidence of statistical significance.
    p = float(2 * t.sf(abs(estimate) / se, n - 1)) if se else 1.0
    perm = np.array(list(product((-1, 1), repeat=n))) @ delta / n
    return {
        "difference": estimate,
        "ci95": [estimate - radius, estimate + radius],
        "p": p,
        "zero_variance": se == 0.0,
        "exact_sign_flip": float(np.mean(np.abs(perm) >= abs(estimate) - 1e-14)),
    }


def summary(records, target, baselines, metrics):
    """metrics maps metric names to +1 for higher, -1 for lower being better."""
    if any(set(batch) != set(SEEDS) for batch in records.values()):
        raise ValueError("Incomplete paired seed panel")
    results = {}
    comparisons = []
    for key, direction in metrics.items():
        vals = {
            method: np.array([batch[s][key] for s in SEEDS])
            for method, batch in records.items()
        }
        strongest = max(baselines, key=lambda b: direction * vals[b].mean())
        stats = {
            m: {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
            for m, v in vals.items()
        }
        tests = {m: paired(vals[target] - v) for m, v in vals.items() if m != target}
        comparisons.extend(tests.values())
        results[key] = {
            "summary": stats,
            "strongest_baseline": strongest,
            "paired_full_minus_other": tests,
        }
    for comparison, p in zip(
        comparisons, holm([r["p"] for r in comparisons]), strict=True
    ):
        comparison["p_holm"] = p
    return results
