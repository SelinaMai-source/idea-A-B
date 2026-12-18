"""Limited audits with a pessimistic lower confidence rule."""

import numpy as np
from sklearn.linear_model import LogisticRegression


def ensemble(x, y, z, seed):
    rng = np.random.default_rng(seed)
    logits = []
    for k in range(7):
        ix = rng.integers(len(y), size=len(y))
        if len(set(y[ix])) < 2:
            pred = np.full(len(z), (1 + y[ix].sum()) / (2 + len(y)))
        else:
            pred = (
                LogisticRegression(C=1.5, max_iter=200)
                .fit(x[ix], y[ix])
                .predict_proba(z)[:, 1]
            )
        logits.append(pred)
    return np.asarray(logits)


def assignment(p, mode, scale):
    p = np.asarray(p)
    return (
        p.mean(0)
        if mode
        in [
            "No-Pessimism",
            "Accepted-Only Co-Training",
            "Fixed-Verifier STaR/ReST",
            "Uncertainty-Only Ensemble",
        ]
        else np.maximum(0, p.mean(0) - scale * p.std(0))
    )


def select(p, mode, limit, rev):
    if limit < 0 or limit > len(p.T) // 10:
        raise ValueError("audit budget exceeded")
    if limit == 0:
        return []
    risk = assignment(p, mode, [1.0, 1.5, 1.0][rev])
    uncertainty = p.std(0) + np.minimum(risk, 1 - risk)
    pos = sorted(np.flatnonzero(risk >= 0.5), key=lambda i: -risk[i])
    neg = sorted(np.flatnonzero(risk < 0.5), key=lambda i: -uncertainty[i])
    if mode == "Fixed-Verifier STaR/ReST":
        return []
    if mode in ("Accepted-Only Co-Training", "No-FalseNeg-Audit"):
        return pos[:limit]
    if mode == "Uncertainty-Only Ensemble":
        return np.argsort(-uncertainty)[:limit].tolist()
    n = max(1, limit // 2) if rev < 2 else max(1, limit // 4)
    chosen = pos[:n] + neg[: limit - n]
    return (chosen + [i for i in neg + pos if i not in chosen])[:limit]
