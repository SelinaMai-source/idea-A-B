"""Paired transfer comparisons for one benchmark in the supplied task order.

The unit is one problem in single() and one independent search seed in multi().
All differences are CERT-RSI minus the named control. Counts of harmful edits
include all ten opportunities, with a zero for a rejected edit. The fraction
of harmful edits among acceptances is reported separately and descriptively.
"""

from collections import Counter

import numpy as np
from scipy.stats import binomtest

PRIMARY = ("AFlow", "MIPROv2", "TextGrad", "ADAS")
SEARCHERS = (*PRIMARY, "DGM")
CONTROLS = ("Original", "No-CSCV", "No-EValue", "Bonferroni", "Naive Holdout")
TARGET = "CERT-RSI"
POLICIES = (*CONTROLS, TARGET)
ROUNDS = 10
DRAWS = 10_000


def _binary(row, key, size):
    if key not in row:
        raise ValueError(f"missing {key}")
    values = np.asarray(row[key])
    if (
        values.ndim != 1
        or not values.size
        or (size is not None and size != len(values))
        or values.dtype.kind not in "biuf"
        or not np.isin(values, (0, 1)).all()
    ):
        raise ValueError(f"{key} must be a matched binary vector")
    return values.astype(np.int64)


def _validated(data):
    size = None
    panel = {}
    for name in SEARCHERS:
        for policy in POLICIES:
            if policy not in data.get(name, {}):
                raise ValueError(f"incomplete panel at {name}/{policy}")
            r = data[name][policy]
            ood = _binary(r, "ood", size)
            size = len(ood)
            accepted = _binary(r, "accepted", ROUNDS)
            bad = _binary(r, "regressive", ROUNDS)
            if np.any(bad > accepted):
                raise ValueError("a rejected edit cannot be counted as a regression")
            panel[name, policy] = (ood, accepted, bad)
    return panel


def _holm(values):
    p = np.asarray(values, float)
    order = np.argsort(p, kind="stable")
    adj = np.empty_like(p)
    adj[order] = np.minimum(
        1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return adj.tolist()


def _mcnemar(delta):
    wins = int(np.count_nonzero(delta > 0))
    losses = int(np.count_nonzero(delta < 0))
    if wins + losses == 0:
        return 1.0
    return float(binomtest(wins, wins + losses, p=0.5, alternative="two-sided").pvalue)


def _sign_flip(delta):
    """Exact two-sided paired test on integer counts, including tied sums."""
    sums = Counter({0: 1})
    for value in delta:
        magnitude = abs(int(value))
        new = Counter()
        for subtotal, n in sums.items():
            new[subtotal + magnitude] += n
            new[subtotal - magnitude] += n
        sums = new
    observed = abs(int(sum(delta)))
    return sum(count for total, count in sums.items() if abs(total) >= observed) / (
        1 << len(delta)
    )


def _intervals(columns, scale, seed):
    """Resample whole matched vectors, sharing one index matrix across contrasts."""
    values = np.column_stack(columns)
    n = values.shape[0]
    rng = np.random.default_rng(seed)
    means = np.empty((DRAWS, values.shape[1]))
    # Bounded memory for large transfer benchmarks. Integer counts keep a
    # true zero exactly zero when the four searchers cancel on a problem.
    chunk = max(1, min(1024, 500_000 // n))
    for start in range(0, DRAWS, chunk):
        b = min(chunk, DRAWS - start)
        indices = rng.integers(n, size=(b, n))
        indices += n * np.arange(b)[:, None]
        weights = np.bincount(indices.ravel(), minlength=b * n).reshape(b, n)
        means[start : start + b] = (weights @ values) / n
    return (np.quantile(means, [0.025, 0.975], axis=0) / np.asarray(scale)).T.tolist()


def _analysis(panels, bootstrap_seed, seed_ids):
    many = seed_ids is not None
    n_seeds = len(panels)
    n = len(panels[0][PRIMARY[0], "Original"][0])
    if any(len(panel[PRIMARY[0], "Original"][0]) != n for panel in panels):
        raise ValueError("inconsistent benchmark sizes across seeds")
    exact = _sign_flip if many else _mcnemar
    scores = {s: {} for s in SEARCHERS}
    contrasts = {s: {} for s in SEARCHERS}
    records = []
    changes = []
    pooled = np.zeros(n_seeds if many else n, dtype=np.int64)
    for name in SEARCHERS:
        for policy in POLICIES:
            ood, accepted, bad = (
                np.stack(x)
                for x in zip(*(p[name, policy] for p in panels), strict=True)
            )
            denominator = int(accepted.sum())
            scores[name][policy] = {
                "ood": float(ood.mean()),
                "accepted": int(accepted.sum()) / n_seeds
                if many
                else int(accepted.sum()),
                "regressive": int(bad.sum()) / n_seeds if many else int(bad.sum()),
                "regressive_rate": float(bad.sum() / denominator)
                if denominator
                else None,
                "regressive_per_round": float(bad.mean()),
            }
        for other in CONTROLS:
            task_diff = np.stack(
                [p[name, TARGET][0] - p[name, other][0] for p in panels]
            )
            round_diff = np.stack(
                [p[name, TARGET][2] - p[name, other][2] for p in panels]
            )
            a = task_diff.sum(1) if many else task_diff[0]
            b = round_diff.sum(1) if many else round_diff[0]
            changes.append(a)
            if name in PRIMARY and other == "Original":
                pooled += a
            rates = [scores[name][m]["regressive_rate"] for m in (TARGET, other)]
            r = {
                "ood_delta": float(task_diff.mean()),
                "ood_p": exact(a),
                "ood_positive_pairs": int((a > 0).sum()),
                "ood_negative_pairs": int((a < 0).sum()),
                "regressive_delta": float(round_diff.sum() / n_seeds),
                "regressive_p": exact(b),
                "regressive_more": int((b > 0).sum()),
                "regressive_fewer": int((b < 0).sum()),
                "regressive_rate_delta": rates[0] - rates[1]
                if None not in rates
                else None,
            }
            if many:
                r["ood_seed_deltas"] = (a / n).tolist()
                r["regressive_seed_deltas"] = b.tolist()
            contrasts[name][other] = r
            records.append(r)

    divisor = n if many else 1
    scale = [divisor] * len(changes) + [divisor * len(PRIMARY)]
    ci = _intervals([*changes, pooled], scale, bootstrap_seed)
    for row, bounds in zip(records, ci[:-1], strict=True):
        row["ood_ci"] = bounds
    for name in ("ood", "regressive"):
        adjusted = _holm([r[name + "_p"] for r in records])
        for r, p in zip(records, adjusted, strict=True):
            r[name + "_p_holm"] = p

    output = {
        "n_questions": n,
        "n_seeds": n_seeds,
        "primary_searchers": list(PRIMARY),
        "reference": "Original",
        "contrast": "CERT-RSI minus control",
        "unit": "seed" if many else "question",
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": int(bootstrap_seed),
        "ci_method": "95% paired percentile bootstrap with shared resampling indices",
        "test": "exact two-sided paired sign flip"
        if many
        else "exact two-sided McNemar",
        "holm_family_size": len(records),
        "holm_families": ["ood", "regressive"],
        "scores": scores,
        "comparisons": contrasts,
        "pooled_delta": float(pooled.mean() / scale[-1]),
        "pooled_ci": ci[-1],
        "passed": bool(ci[-1][0] > 0),
        "rule": "The pooled 95% lower endpoint against Original must exceed zero. The screen has no multiplicity correction.",
        "notes": [
            "Matching assumes identical task order across all policies and searchers.",
            "The pooled contrast gives equal weight to the four primary searchers and excludes DGM.",
            "Regression rates divide regressions by acceptances. Zero acceptances give an undefined rate.",
            "Regression tests compare counts over all rounds. The rate conditional on acceptance is descriptive.",
            "Holm adjustment is separate for the transfer and regression families.",
        ],
    }
    if many:
        output.update(
            seeds=seed_ids,
            pooled_seed_deltas=(pooled / scale[-1]).tolist(),
            pooled_p=exact(pooled),
            minimum_two_sided_p=2.0 ** (1 - n_seeds),
        )
        output["notes"] += [
            "One paired contrast per seed avoids treating repeated tasks or searchers as independent replicates.",
            "Exact sign flips assume independent seeds and symmetry of paired contrasts under the null.",
            "Counts are per-seed means. Conditional rates pool accepted edits across seeds.",
            f"With {n_seeds} seeds, the smallest attainable exact two-sided p is {2.0 ** (1 - n_seeds):g} before ties. The seed bootstrap has limited resolution and can give a degenerate interval.",
            "A positive screen alone does not establish significance across seeds.",
        ]
    else:
        output["notes"] += [
            "The question bootstrap conditions on one realized search. It does not estimate variation across search seeds.",
            "Adaptive edits share ancestry and rounds may be dependent. The paired round tests are exploratory even after Holm correction.",
        ]
    return output


def single(data, seed=17):
    """Condition on one search. Resample problems together across all policies."""
    return _analysis([_validated(data)], int(seed), None)


def multi(batch):
    """Use independent search seeds as the replicates for every contrast."""
    panels = {int(seed): _validated(data) for seed, data in batch.items()}
    if len(panels) != len(batch) or len(panels) < 2:
        raise ValueError("two or more distinct search seeds required")
    ids = sorted(panels)
    return _analysis([panels[seed] for seed in ids], 17, ids)
