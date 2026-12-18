"""Greedy marginal utility under description length and time bounds."""

import numpy as np


def redundancy(a, b):
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.std() == 0 or y.std() == 0:
        return float(np.array_equal(x, y))
    return max(0.0, float(np.corrcoef(x, y)[0, 1]))


def select(records, mode, rev, token_limit, latency_limit):
    chosen = []
    tokens = 0
    ms = 0.0
    candidates = list(range(len(records)))
    while candidates:
        ranking = []
        for i in candidates:
            r = records[i]
            similarity = max(
                (redundancy(r["failure"], records[k]["failure"]) for k in chosen),
                default=0.0,
            )
            penalty = (
                0
                if mode == "No-Correlation-Penalty"
                else [0.2, 0.4, 0.2][rev] * similarity
            )
            weight = 0.0004 if rev < 2 else 0.001
            time = 0 if mode == "No-Latency-Budget" else r["ms"]
            marginal = (
                r["gain"]
                - weight * r["tokens"]
                - 0.015 * time / max(latency_limit, 1)
                - penalty
            )
            if (
                tokens + r["tokens"] <= token_limit
                and ms + time <= latency_limit
                and marginal > 0
            ):
                ranking.append((marginal / max(r["tokens"], 1), i, time))
        if not ranking:
            break
        _, i, cost = max(ranking)
        chosen.append(i)
        tokens += records[i]["tokens"]
        ms += cost
        candidates.remove(i)
    return chosen
