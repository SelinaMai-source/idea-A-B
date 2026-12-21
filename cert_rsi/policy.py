"""Fit-only editing rules and paired certification on fresh ordered tasks.

Each round freezes at most one edit before seeing its 64 certification pairs.
Under the conditional sign null, the inherited exact boundary controls any
crossing during that round. A union bound covers all rounds for a single
method and seed. A separate risk calculation assumes independent identically
distributed certification pairs. Neither result validates reuse of tasks.
"""

import math
from functools import cache, lru_cache
from importlib import import_module
from itertools import combinations

import numpy as np
from scipy.special import betaincinv

_evidence = import_module("11_CERT_RSI.method_v5")
METHODS = (
    "Base",
    "Greedy",
    "Naive Holdout",
    "Bonferroni",
    "No-CSCV",
    "No-EValue",
    "CERT-RSI",
)
ALPHA = 0.05
HORIZON = 64
RISK_MARGIN = 0.10
TOKEN_MULTIPLIER = 1.25
BLOCKS = 4
INSTABILITY_CUTOFF = 0.50
_CSCV = ("No-EValue", "CERT-RSI")
_SCREEN = (*_CSCV, "No-CSCV")
_E_TEST = ("No-CSCV", "CERT-RSI")


def _count(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("positive integer count required")
    return int(n)


def _check(method):
    if method not in METHODS:
        raise ValueError("unregistered admission rule")


def _arrays(rows):
    if not rows:
        raise ValueError("empty paired observations")
    for r in rows:
        if not all(isinstance(r[k], (bool, np.bool_)) for k in ("passed", "risk")):
            raise ValueError("expected boolean pass and risk outcomes")
        if (
            isinstance(r["tokens"], bool)
            or not isinstance(r["tokens"], (int, np.integer))
            or r["tokens"] < 0
        ):
            raise ValueError("expected nonnegative token counts")
    return np.array(
        [[r["passed"], r["risk"], r["tokens"]] for r in rows], dtype=np.int64
    ).T


def _pair(incumbent, candidate):
    if len(incumbent) != len(candidate):
        raise ValueError("unequal paired streams")
    for left, right in zip(incumbent, candidate, strict=True):
        for key in ("task_id", "problem_id", "qid", "id"):
            if left.get(key) != right.get(key):
                raise ValueError("task order mismatch")
    return _arrays(incumbent), _arrays(candidate)


def _cscv(delta):
    """Two-strategy CSCV per edit against its incumbent.

    Treat each edit as a separate two-strategy experiment. On every directed
    2-of-4 split, count an in-sample win only for a positive paired gain.
    In those splits measure how often its held-out rank falls below the
    incumbent. A held-out tie costs half an error. This preserves the identity
    of the edit across splits, even when the pooled winner changes.
    """
    if len(delta) < BLOCKS:
        raise ValueError("four nonempty fit blocks required")
    blocks = np.array_split(delta, BLOCKS)
    sums = [int(b.sum()) for b in blocks]
    total = sum(sums)
    held = []
    for a, b in combinations(range(BLOCKS), 2):
        fit = sums[a] + sums[b]
        if fit > 0:
            held.append(total - fit)
    wins = sum(x > 0 for x in held)
    ties = held.count(0)
    losses = len(held) - wins - ties
    return {
        "block_sums": sums,
        "directed_splits": 6,
        "in_sample_wins": len(held),
        "held_wins": wins,
        "held_ties": ties,
        "held_losses": losses,
        "instability": (losses + 0.5 * ties) / len(held) if held else 1.0,
    }


def select(
    method: str, incumbent: list[dict], candidates: dict[str, list[dict]]
) -> dict:
    """Return one named fit choice or abstain without consulting certification."""
    _check(method)
    result = {"method": method, "choice": None, "candidates": {}, "fit_gain": None}
    if method == "Base":
        return {**result, "reason": "fixed base"}
    eligible = []
    for key in sorted(candidates):
        if not isinstance(key, str):
            raise TypeError("candidate name must be a string")
        old, new = _pair(incumbent, candidates[key])
        delta = new[0] - old[0]
        gain = float(delta.mean())
        risk = float((new[1] - old[1]).mean())
        old_tokens, new_tokens = int(old[2].sum()), int(new[2].sum())
        entry = {
            "fit_gain": gain,
            "risk_change": risk,
            "incumbent_tokens": old_tokens,
            "candidate_tokens": new_tokens,
            "reason": "eligible",
        }
        instability = 0.0
        if gain <= 0:
            entry["reason"] = "nonpositive fit gain"
        elif method in _SCREEN and risk > RISK_MARGIN:
            entry["reason"] = "fit risk"
        elif method in _SCREEN and new_tokens > TOKEN_MULTIPLIER * old_tokens:
            entry["reason"] = "fit cost"
        elif method in _CSCV:
            entry.update(_cscv(delta))
            instability = entry["instability"]
            if instability >= INSTABILITY_CUTOFF:
                entry["reason"] = "unstable"
        if entry["reason"] == "eligible":
            eligible.append((instability, -gain, key))
        result["candidates"][key] = entry
    if not eligible:
        return {**result, "reason": "no eligible edit"}
    _, negative, key = min(eligible)
    return {**result, "choice": key, "fit_gain": -negative, "reason": "selected"}


@cache
def _sign_p(wins, losses):
    """Exact one-sided conditional sign test. Discard paired ties."""
    n = wins + losses
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / (1 << n)


@cache
def _risk_upper(added, rounds):
    # P(new adverse) - P(old adverse) <= P(new adverse AND old safe).
    # Invert the exact binomial test on the latter event, at a fixed horizon.
    if added == HORIZON:
        return 1.0
    return float(betaincinv(added + 1, HORIZON - added, 1 - ALPHA / rounds))


def _sequential(delta, rounds):
    return _evidence.evidence(
        delta, edits=rounds, revisions=1, alpha=ALPHA, planned_horizon=HORIZON
    )


def _cert_pair(incumbent, candidate):
    if len(incumbent) != HORIZON:
        raise ValueError("exactly 64 fresh paired tasks required")
    old, new = _pair(incumbent, candidate)
    return new[0] - old[0], new[1] - old[1]


def decide(
    method: str, incumbent: list[dict], candidate: list[dict], rounds: int
) -> dict:
    """Use fit rows for Greedy, fresh certification rows for all other edit tests.

    Only one candidate per round can reach this function. Positive endpoint
    gain and the risk bound are additional requirements after any evidence
    crossing. No-EValue intentionally removes both inferential checks.
    """
    _check(method)
    rounds = _count(rounds)
    if method == "Base":
        return {"method": method, "accepted": False, "source": "none"}
    if method == "Greedy":
        old, new = _pair(incumbent, candidate)
        gain = float((new[0] - old[0]).mean())
        return {"method": method, "accepted": gain > 0, "source": "fit", "gain": gain}
    diff, harm = _cert_pair(incumbent, candidate)
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    row = {
        "method": method,
        "source": "cert",
        "gain": float(diff.mean()),
        "paired_count": len(diff),
        "wins": wins,
        "losses": losses,
        "ties": len(diff) - wins - losses,
        "risk_change": float(harm.mean()),
        "accepted": wins > losses,
        "reason": "positive gain" if wins > losses else "nonpositive gain",
    }
    if method == "Bonferroni":
        p = _sign_p(wins, losses)
        row.update(
            p=p,
            adjusted_p=min(1.0, p * rounds),
            alpha_per_round=ALPHA / rounds,
            accepted=p <= ALPHA / rounds,
        )
        row["reason"] = "sign test passed" if row["accepted"] else "sign test failed"
    elif method in _E_TEST:
        ev = _sequential(diff, rounds)
        added = int((harm > 0).sum())
        upper = _risk_upper(added, rounds)
        row.update(
            evidence=ev,
            crossed=ev["crossed"],
            alpha_per_round=ALPHA / rounds,
            risk_added=added,
            risk_upper=upper,
            risk_margin=RISK_MARGIN,
            risk_ok=upper <= RISK_MARGIN,
        )
        if not ev["crossed"]:
            row.update(accepted=False, reason="evidence below boundary")
        elif upper > RISK_MARGIN:
            row.update(accepted=False, reason="risk noninferiority not established")
    return row


@lru_cache(maxsize=16)
def _null_tables(rounds):
    """Vectorize the same exact evidence inequalities over all attainable states."""
    ev = _sequential(np.zeros(HORIZON), rounds)
    threshold = ev["threshold"]
    if not threshold.is_integer():
        raise ValueError("integer boundary required at the registered family level")
    cross = np.zeros((HORIZON + 1, HORIZON + 1), dtype=bool)
    sign = np.zeros_like(cross)
    for n, states in enumerate(_evidence._grid(HORIZON)):
        for w, (num, den) in enumerate(states):
            cross[w, n - w] = num >= int(threshold) * den
            sign[w, n - w] = _sign_p(w, n - w) <= ALPHA / rounds
    risk = np.array([_risk_upper(k, rounds) <= RISK_MARGIN for k in range(HORIZON + 1)])
    return cross, sign, risk, ev["null_crossing_bound"]


def null_diagnostic(
    incumbent: list[dict],
    candidate: list[dict],
    rounds: int,
    *,
    seed: int = 17,
    draws: int = 1000,
) -> dict:
    """Conditional sign-exchange diagnostic on one real, frozen pair panel.

    Each simulated round draws independent fair swaps of the complete paired
    outcomes at each task, preserving ties, order and risk dependence. All
    selectors are held fixed. The resulting family rates describe replicated
    draws of these outcomes, not the adaptive policy's population error.
    """
    rounds, draws = _count(rounds), _count(draws)
    delta, harm = _cert_pair(incumbent, candidate)
    cross, sign, risk, bound = _null_tables(rounds)
    rng = np.random.default_rng(seed)
    hits = {}
    for t in range(rounds):
        direction = 2 * rng.integers(0, 2, size=(draws, HORIZON), dtype=np.int8) - 1
        success = direction * delta
        wins = (success > 0).cumsum(1)
        losses = (success < 0).cumsum(1)
        crossed = cross[wins, losses].any(1)
        added = (direction * harm > 0).sum(1)
        w, l = wins[:, -1], losses[:, -1]
        positive = w > l
        joint = crossed & positive & risk[added]
        outcome = {
            "Naive Holdout": positive,
            "Bonferroni": sign[w, l],
            "No-CSCV": joint,
            "No-EValue": positive,
            "CERT-RSI": joint,
            "evidence_only": crossed,
        }
        for method, hit in outcome.items():
            if not t:
                hits[method] = np.empty((rounds, draws), dtype=bool)
            hits[method][t] = hit
    rates = {}
    for method, hit in hits.items():
        family = hit.any(axis=0)
        rates[method] = {
            "per_round": hit.mean(axis=1).tolist(),
            "mean_rate": float(hit.mean()),
            "family_hits": int(family.sum()),
            "family_rate": float(family.mean()),
            "cumulative": np.maximum.accumulate(hit, axis=0).mean(axis=1).tolist(),
        }
    return {
        "design": "conditional paired swaps with a frozen edit",
        "seed": int(seed),
        "draws": draws,
        "rounds": rounds,
        "paired_count": HORIZON,
        "discordances": int(np.count_nonzero(delta)),
        "alpha_per_round": ALPHA / rounds,
        "evidence_round_bound": bound,
        "evidence_family_bound": rounds * bound,
        "rates": rates,
    }
