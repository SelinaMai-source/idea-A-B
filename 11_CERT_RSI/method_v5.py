"""Fit-only symmetric selection and sequential evidence for a frozen planner edit.

For paired success differences X_t in [-1,1] the null is E[X_t | past] <= 0
at every step, conditional on the edit and all fitting choices. Each fixed
coefficient l in [0,1) gives a nonnegative factor 1 + l X_t with conditional
expectation at most one. A fixed convex mixture of the running products is
therefore a nonnegative supermartingale starting at one. By Ville's inequality
its probability of ever crossing K R / alpha under that null is at most
alpha / (K R). A union bound covers up to K edits in each of R revisions
within one seed and method. Separate seeds and methods have separate families.

For a horizon announced before collection and X_t in {-1,0,1}, ties
leave all components unchanged. Given the past, the chance of a positive
difference conditional on a discordance is at most 1/2 whenever defined.
Couple each successive discordance to a fresh fair sign. Replacing losses
with wins increases every component, and after at most H discordances filling
out the fair sequence to H cannot undo a prior crossing. Thus the H-step
fair-sign crossing probability upper bounds that under the conditional null,
even when ties are adaptive. We invert this probability using integer path
counts and exact rational boundary comparisons. This smaller cutoff is valid
only within the declared horizon. For general bounded streams omit the
horizon to retain Ville's unbounded-time guarantee.

The streams must be fresh for the tested edit, in prespecified order. Reusing
observations for order selection or counting dependent reruns as independent
wins can invalidate the conditional null. Safety is an observed no-increase
check and carries no sequential confidence claim.
"""

import math
from fractions import Fraction
from functools import lru_cache
from itertools import combinations

import numpy as np

MODES = ("CERT-RSI-v5", "Greedy", "No-EValue", "No-CSCV")
PERCENTAGES = (15, 45, 75, 99)
TWENTIETHS = (2, 3, 5, 10)
COEFFICIENTS = tuple(c / 100 for c in PERCENTAGES)
WEIGHTS = tuple(w / 20 for w in TWENTIETHS)
LOG_WEIGHTS = np.log(WEIGHTS)


def _paired(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not x.size or not np.all(np.abs(x) <= 1):
        raise ValueError("one nonempty bounded sequence of paired differences required")
    return x


def _threshold(edits, revisions, alpha):
    for count in (edits, revisions):
        if (
            not isinstance(count, (int, np.integer))
            or isinstance(count, bool)
            or count < 1
        ):
            raise ValueError("positive integer counts required")
    if not 0 < alpha < 1:
        raise ValueError("invalid family error rate")
    level = int(edits) * int(revisions) / float(alpha)
    if not math.isfinite(level):
        raise ValueError("unrepresentable threshold")
    return level


def _horizon(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("declare a positive integer horizon before collecting pairs")
    return int(n)


def _ratio(wins, losses):
    # Exact mixture value with one denominator shared by all states at this depth.
    numerator = sum(
        w * (100 + c) ** wins * (100 - c) ** losses
        for w, c in zip(TWENTIETHS, PERCENTAGES, strict=True)
    )
    return numerator, 20 * 100 ** (wins + losses)


@lru_cache(maxsize=4)
def _grid(horizon):
    return tuple(
        tuple(_ratio(i, t - i) for i in range(t + 1)) for t in range(horizon + 1)
    )


@lru_cache(maxsize=128)
def fair_crossing_probability(threshold, planned_horizon):
    """Exact first-hit probability through H, with two equiprobable signs per step."""
    h = _horizon(planned_horizon)
    boundary = Fraction(threshold)
    if boundary <= 1:
        raise ValueError("boundary must exceed initial evidence")
    surviving = [1]
    for row in _grid(h)[1:]:
        # Count only histories still below the boundary throughout their prefixes.
        previous = [0, *surviving, 0]
        surviving = [
            previous[i] + previous[i + 1]
            if num * boundary.denominator < den * boundary.numerator
            else 0
            for i, (num, den) in enumerate(row)
        ]
    return Fraction(2**h - sum(surviving), 2**h)


@lru_cache(maxsize=32)
def _finite_boundary(edits, revisions, alpha, h):
    _threshold(edits, revisions, alpha)
    rate = Fraction(str(alpha)) / (int(edits) * int(revisions))
    lo, hi = 1, math.floor(1 / rate)
    # If no integer can improve on a nonintegral Ville boundary, retain Ville.
    if hi < 2 or fair_crossing_probability(hi, h) > rate:
        return 1 / rate
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fair_crossing_probability(mid, h) <= rate:
            hi = mid
        else:
            lo = mid
    return Fraction(hi)


def minimum_wins(edits, revisions=3, alpha=0.05, max_gain=1.0, *, planned_horizon=None):
    """Fewest maximal wins needed even with no losses and any number of ties.

    This feasibility bound is optimistic. It does not assert a level of power.
    """
    if planned_horizon is not None:
        if max_gain != 1.0:
            raise ValueError("finite calibration requires unit discordant differences")
        boundary = _finite_boundary(edits, revisions, alpha, _horizon(planned_horizon))
        n = 1
        while Fraction(*_ratio(n, 0)) < boundary:
            n += 1
        return n
    target = math.log(_threshold(edits, revisions, alpha))
    if not 0 < max_gain <= 1:
        raise ValueError("invalid maximum gain")
    step = np.log1p(np.multiply(COEFFICIENTS, max_gain))
    lo, hi = 0, 1
    while np.logaddexp.reduce(LOG_WEIGHTS + hi * step) < target:
        hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if np.logaddexp.reduce(LOG_WEIGHTS + mid * step) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def evidence(paired_diffs, edits, revisions=3, alpha=0.05, *, planned_horizon=None):
    """One-based first crossing. A finite design must be specified before sampling."""
    x = _paired(paired_diffs)
    ville = _threshold(edits, revisions, alpha)
    minimum = minimum_wins(edits, revisions, alpha, planned_horizon=planned_horizon)
    if planned_horizon is None:
        components = np.cumsum(np.log1p(np.outer(x, COEFFICIENTS)), axis=0)
        path = np.logaddexp.reduce(components + LOG_WEIGHTS, axis=1)
        hit = np.flatnonzero(path >= math.log(ville))
        crossing = int(hit[0]) + 1 if hit.size else None
        log_end = float(path[-1])
        log_peak = max(0.0, float(path.max()))
        threshold = ville
        null_bound = 1 / ville
    else:
        planned_horizon = _horizon(planned_horizon)
        if len(x) > planned_horizon or not np.isin(x, [-1, 0, 1]).all():
            raise ValueError(
                "binary paired stream exceeds its declared support or horizon"
            )
        threshold = _finite_boundary(edits, revisions, alpha, planned_horizon)
        null_bound = float(fair_crossing_probability(threshold, planned_horizon))
        grid = _grid(planned_horizon)
        wins = losses = 0
        peak = Fraction(1)
        crossing = None
        for t, diff in enumerate(x, 1):
            wins += int(diff > 0)
            losses += int(diff < 0)
            current = Fraction(*grid[wins + losses][wins])
            peak = max(peak, current)
            if crossing is None and current >= threshold:
                crossing = t
        # Threshold decisions are exact. Logs and display values are diagnostics.
        log_peak = math.log(peak)
        log_end = math.log(current)
    return {
        "threshold": float(threshold),
        "ville_threshold": ville,
        "planned_horizon": planned_horizon,
        "null_crossing_bound": null_bound,
        "minimum_wins": minimum,
        "feasible_count": bool(len(x) >= minimum),
        "paired_count": len(x),
        "wins": int((x > 0).sum()),
        "ties": int((x == 0).sum()),
        "losses": int((x < 0).sum()),
        "crossed": crossing is not None,
        "first_crossing": crossing,
        "end": math.exp(min(700, log_end)),
        "peak": math.exp(min(700, log_peak)),
        "log_end": log_end,
        "log_peak": log_peak,
    }


def _fit_differences(candidate_values, baseline_values):
    x = np.asarray(candidate_values, dtype=float)
    y = np.asarray(baseline_values, dtype=float)
    if x.ndim != 2 or not x.size or y.shape != (x.shape[1],):
        raise ValueError(
            "expected candidates by paired fit samples and one incumbent vector"
        )
    if not np.all((x >= 0) & (x <= 1)) or not np.all((y >= 0) & (y <= 1)):
        raise ValueError("fit scores must be bounded successes")
    return x - y


def cscv(candidate_values, baseline_values, blocks=4):
    """Estimate instability of the fit winner rule on symmetric half splits.

    Average uniformly over in-fold maximizers. On the complement an edit must
    beat zero and, if competitors exist, the median candidate gain. An exact tie at
    this boundary contributes half an error. An entirely flat panel thus has
    instability 0.5, which cannot pass the strict stability criterion.
    """
    gains = _fit_differences(candidate_values, baseline_values)
    if (
        not isinstance(blocks, (int, np.integer))
        or blocks < 2
        or blocks % 2
        or blocks > gains.shape[1]
    ):
        raise ValueError("an even number of nonempty blocks is required")
    parts = np.array_split(np.arange(gains.shape[1]), blocks)
    errors = []
    for selected in combinations(range(blocks), blocks // 2):
        train = np.concatenate([parts[i] for i in selected])
        validation = np.concatenate(
            [parts[i] for i in range(blocks) if i not in selected]
        )
        score = gains[:, train].mean(axis=1)
        winners = np.isclose(score, score.max(), rtol=0, atol=1e-12)
        held = gains[:, validation].mean(axis=1)
        boundary = max(0.0, float(np.median(held))) if len(held) > 1 else 0.0
        tied = np.isclose(held[winners], boundary, rtol=0, atol=1e-12)
        errors.append(float(np.where(tied, 0.5, held[winners] < boundary).mean()))
    return float(np.mean(errors))


def select(candidate_values, baseline_values, mode, blocks=4, cutoff=0.50):
    """Freeze the candidate index before receiving any certification observations."""
    if mode not in MODES or not 0 < cutoff <= 0.5:
        raise ValueError("invalid selection rule")
    gains = _fit_differences(candidate_values, baseline_values).mean(axis=1)
    index = int(np.argmax(gains))
    instability = cscv(candidate_values, baseline_values, blocks)
    stable = instability < cutoff
    eligible = (
        bool(gains[index] > 0) if mode == "Greedy" else (mode == "No-CSCV" or stable)
    )
    return {
        "mode": mode,
        "index": index,
        "fit_gain": float(gains[index]),
        "instability": instability,
        "blocks": int(blocks),
        "cutoff": float(cutoff),
        "stable": stable,
        "eligible": eligible,
    }


def gate(
    mode,
    paired_diffs,
    risk_diffs,
    edits,
    selection,
    revisions=3,
    alpha=0.05,
    *,
    planned_horizon=None,
):
    """Decide using a frozen fit selection, full paired means and any crossing."""
    if mode not in MODES or mode != selection["mode"]:
        raise ValueError("selection mode mismatch")
    success = _paired(paired_diffs)
    risk = _paired(risk_diffs)
    if risk.shape != success.shape:
        raise ValueError("one risk difference per paired success required")
    evidence_row = evidence(
        success, edits, revisions, alpha, planned_horizon=planned_horizon
    )
    gain = float(success.mean())
    harm = float(risk.mean())
    if mode == "Greedy":
        accepted = selection["fit_gain"] > 0
    else:
        accepted = (
            (mode == "No-CSCV" or selection["stable"])
            and gain > 0
            and harm <= 0
            and (mode == "No-EValue" or evidence_row["crossed"])
        )
    return {
        **evidence_row,
        "accepted": bool(accepted),
        "success_gain": gain,
        "safety_change": harm,
    }
