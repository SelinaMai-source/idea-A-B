"""Pair methods before resampling. Collapse training seeds within prompt first."""

import numpy as np

from .inference import holm


def inference(contrasts, *, clusters=None, n=10000):
    out = {}
    for key, values in contrasts.items():
        delta = np.asarray(values, dtype=float)
        if delta.ndim != 1 or len(delta) < 500 or not np.isfinite(delta).all():
            raise ValueError(f"Need 500 paired finite prompts for {key}")
        units = delta
        if clusters is not None:
            if len(clusters) != len(delta):
                raise ValueError("Unmatched cluster IDs")
            _, i, count = np.unique(clusters, return_inverse=True, return_counts=True)
            if len(set(count)) != 1:
                raise ValueError("Unbalanced prompt clusters")
            units = np.bincount(i, weights=delta) / count
        rng = np.random.default_rng(2471)
        est = units.mean()

        def draws(data, rng=rng, est=est):
            boot, extreme = [], 0
            for first in range(0, n, 200):
                size = (min(n - first, 200), len(data))
                boot.extend(data[rng.integers(len(data), size=size)].mean(1))
                signs = 1 - 2 * rng.integers(2, size=size)
                extreme += int((abs((data * signs).mean(1)) >= abs(est) - 1e-12).sum())
            return np.quantile(boot, [0.025, 0.975]).tolist(), (1 + extreme) / (n + 1)

        ci, p = draws(units)
        row = {
            "difference": float(est),
            "prompts": len(delta),
            "independent_units": len(units),
            "resamples": n,
            "bootstrap95": ci,
            "permutation_p": p,
        }
        if clusters is not None:
            row["prompt_bootstrap95"], row["prompt_permutation_descriptive"] = draws(
                delta
            )
        out[key] = row
    for row, p in zip(
        out.values(), holm([row["permutation_p"] for row in out.values()]), strict=True
    ):
        row["holm_p"] = p
    return out
