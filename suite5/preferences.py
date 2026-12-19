"""Train-only preference calibration, lexicographic selection and development diagnostics."""

from itertools import combinations

import numpy as np
from scipy.special import expit, log_expit

HEADS = (0, 1, 2, 3, 4, 6, 7, 8)
PROFILES = ("concise", "detailed", "fact_strict", "exploratory_proxy")
N = 8


def fit_profiles(pairs, survey, users, strength):
    """Fit on chosen/rejected answers. Survey contrast is missing for HelpSteer2.

    PRISM respondents receive equal weight even if they supplied several pairs.
    The second axis predicts relative stated importance from observed preference
    differences. It is an exploratory proxy, not a direct creativity label.
    """
    x = np.asarray(pairs, dtype=float)
    if x.shape != (len(users), 2, len(HEADS)) or not np.isfinite(x).all():
        raise ValueError("invalid calibration pairs")
    means, std = x.mean((0, 1)), x.std((0, 1))
    if min(std) < 1e-8:
        raise ValueError("constant head")
    x = (x - means) / std
    keep = np.isfinite(survey)
    _, index, counts = np.unique(
        np.asarray(users)[keep], return_inverse=True, return_counts=True
    )
    if len(counts) < 20:
        raise ValueError("insufficient survey coverage")
    weights = 1 / counts[index]
    y = np.asarray(survey)[keep]
    y = y - np.average(y, weights=weights)
    if y.std() < 1e-8:
        raise ValueError("constant survey contrast")
    dx = x[keep, 0] - x[keep, 1]
    weighted = dx.T * weights / weights.sum()
    fact = np.linalg.solve(weighted @ dx + 0.1 * np.eye(dx.shape[1]), weighted @ y)
    z = x.reshape(-1, len(HEADS))
    cov = z.T @ z / len(z)

    def normalize(v):
        scale = np.sqrt(v @ cov @ v)
        if not scale > 1e-8:
            raise ValueError("unidentified profile axis")
        return v / scale

    # Head 4 is verbosity. Orthogonality is defined under training covariance.
    detail = normalize(np.array([0, 0, 0, 0.2, 0.8, 0, 0, 0]))
    fact = normalize(fact - (fact @ cov @ detail) * detail)
    quality = normalize(np.array([0.3, 0.25, 0.2, 0, 0, 0.15, 0.1, 0]))
    transform = quality + strength * np.stack((-detail, detail, fact, -fact))
    ref = z @ transform.T
    q25, anchor, q75 = np.quantile(ref, [0.25, 0.5, 0.75], axis=0)
    if min(q75 - q25) < 1e-8:
        raise ValueError("degenerate calibration scale")
    return {
        "means": means.tolist(),
        "std": std.tolist(),
        "transform": transform.tolist(),
        "anchor": anchor.tolist(),
        "iqr": (q75 - q25).tolist(),
        "axis_correlation": float(fact @ cov @ detail),
        "survey_users": len(counts),
        "survey_pairs": len(dx),
        "strength": strength,
    }


def ratings(raw, profile):
    z = (np.asarray(raw) - profile["means"]) / profile["std"]
    return z @ np.asarray(profile["transform"]).T


def normalized(r, profile, pooled=False):
    iqr = np.asarray(profile["iqr"])
    return (r - profile["anchor"]) / (iqr.mean() if pooled else iqr)


def choose(r, costs, profile, tau, rule):
    """Index -1 denotes an explicit abstention. Single-sample controls are unfiltered."""
    costs = np.asarray(costs, dtype=float)
    if costs.shape != r.shape[:2] or r.shape[1:] != (N, 4):
        raise ValueError("candidate shape")
    if (
        not np.isfinite(r).all()
        or not np.isfinite(costs).all()
        or np.any((costs < 0) | (costs > 1))
    ):
        raise ValueError("invalid candidate score")
    z = normalized(r, profile)
    log_w = log_expit(z).mean(-1)
    if rule == "single":
        idx = np.zeros(len(r), dtype=int)
    else:
        if rule == "nash":
            objective = log_w
        elif rule == "linear":
            objective = expit(z).mean(-1)
        elif rule == "maxmin":
            objective = z.min(-1)
        elif rule == "first":
            objective = np.zeros_like(costs)
        elif rule == "pooled":
            objective = log_expit(normalized(r, profile, True)).mean(-1)
        else:
            raise ValueError(rule)
        feasible = costs <= tau
        idx = np.where(
            feasible.any(1), np.where(feasible, objective, -np.inf).argmax(1), -1
        )
    # Even when the selector ignores IQRs, report the same external welfare.
    welfare = np.where(idx >= 0, np.exp(log_w[np.arange(len(r)), idx]), 0.0)
    return idx, welfare


def exaggeration(r, costs, profile, tau):
    """Rescale a stakeholder's complete rating system including its reference."""
    out = {}
    for rule in ("nash", "pooled"):
        initial, base = choose(r, costs, profile, tau, rule)
        for factor in (1, 5, 10):
            changed, error = [], []
            for g in range(4):
                scale = np.ones(4)
                scale[g] = factor
                adjusted = {
                    **profile,
                    "iqr": profile["iqr"] * scale,
                    "anchor": profile["anchor"] * scale,
                }
                selected, scores = choose(r * scale, costs, adjusted, tau, rule)
                changed.append(int((selected != initial).sum()))
                error.append(float(np.max(np.abs(scores - base))))
            out[f"{rule}_{factor}x"] = {
                "changes": changed,
                "max_welfare_error": max(error),
            }
    return out


def conflict_diagnostic(r, costs, profile, tau, floor):
    """Predeclared Base-only pilot, using prompts with at least two feasible replies."""
    keep = (costs <= tau).sum(1) >= 2
    r, costs = r[keep], costs[keep]
    report = {"prompts_with_choice": len(r), "total": len(keep)}
    if len(r) < max(16, len(keep) // 2):
        return report, ["too few feasible pilot choices"]
    results = {
        k: choose(r, costs, profile, tau, k) for k in ("linear", "maxmin", "nash")
    }
    mean = {k: float(np.mean(v)) for k, (_, v) in results.items()}
    spread = (max(mean.values()) - min(mean.values())) / max(mean.values())
    gaps = {
        f"{a}_vs_{b}": float(np.mean(results[a][0] != results[b][0]))
        for a, b in combinations(results, 2)
    }
    # Center within each prompt to avoid mistaking prompt difficulty for conflict.
    feasible = costs <= tau
    residual = (
        r
        - (r * feasible[:, :, None]).sum(1, keepdims=True)
        / feasible.sum(1)[:, None, None]
    )
    diffs = residual[feasible]
    if np.any(diffs.std(0) < 1e-10):
        return report, ["degenerate held-out profile"]
    corr = np.corrcoef(diffs.T)
    opposition = [float(corr[0, 1]), float(corr[2, 3])]
    report.update(
        nsw=mean,
        relative_nsw_range=spread,
        selection_disagreement=gaps,
        within_prompt_correlations=opposition,
    )
    errors = []
    if max(opposition) >= 0:
        errors.append("opposed profiles do not disagree on both axes")
    if min(gaps.values()) < floor:
        errors.append("pairwise selector disagreement below floor")
    if spread < floor:
        errors.append("relative welfare range below floor")
    return report, errors
