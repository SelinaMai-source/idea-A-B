"""CPU-only certification design study. The live replay policy is unchanged."""

from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module

import numpy as np
from scipy.stats import binom

evidence = import_module("11_CERT_RSI.method_v5")
BLOCK = 64
POOL = 640
ROUNDS = 10
ALPHA = 0.05
# Integer weights / 80. Spending starts only at the first launched comparison.
WEIGHTS = (40, 16) + (3,) * 8
GAMMA = np.array(WEIGHTS) / sum(WEIGHTS)
RISK_MARGIN = 0.10


@dataclass(frozen=True)
class Plan:
    name: str
    blocks: int
    rule: str
    futility: bool = False
    risk: bool = True

    def __post_init__(self):
        if self.blocks not in (1, 2, 3):
            raise ValueError("invalid cap")
        if self.rule not in ("legacy", "bonf", "spend", "elond", "sign_lond"):
            raise ValueError("unknown rule")
        if self.rule == "legacy" and self.blocks != 1:
            raise ValueError("legacy calibration ends at 64")

    @property
    def fixed(self):
        return self.rule in ("bonf", "sign_lond")


PLANS = [
    Plan("Bonf64-original", 1, "bonf", risk=False),
    Plan("Bonf64", 1, "bonf"),
    Plan("E149", 1, "legacy"),
    Plan("eLOND64", 1, "elond"),
    *[
        p
        for b in (2, 3)
        for p in (
            Plan(f"Bonf{b * BLOCK}", b, "bonf"),
            Plan(f"SignLOND{b * BLOCK}", b, "sign_lond"),
            Plan(f"Spend{b * BLOCK}", b, "spend"),
            Plan(f"eLOND{b * BLOCK}", b, "elond"),
            Plan(f"eLOND{b * BLOCK}-stop", b, "elond", futility=True),
        )
    ],
]


@lru_cache(maxsize=1)
def tables():
    """Compare the rational E mixture to all attainable boundaries exactly.

    Integer codes rank the crossed boundaries, including the finite legacy
    cutoff. A max over all prefixes therefore implements first crossing.
    """
    from fractions import Fraction

    n = BLOCK * 3
    cuts = {Fraction(149)}
    for i, weight in enumerate(WEIGHTS):
        for d in range(i + 1):
            cuts.add(Fraction(1600, weight * (1 + d)))
    cuts = sorted(cuts)
    rank = np.zeros((n + 1, n + 1), dtype=np.uint8)
    for length, states in enumerate(evidence._grid(n)):
        for w, (num, den) in enumerate(states):
            rank[w, length - w] = sum(
                num * c.denominator >= den * c.numerator for c in cuts
            )
    w, loss = np.indices((n + 1, n + 1))
    sign = binom.sf(w - 1, w + loss, 0.5)
    lookup = np.zeros((10, 10), dtype=int)
    for i, weight in enumerate(WEIGHTS):
        for d in range(i + 1):
            lookup[i, d] = 1 + cuts.index(Fraction(1600, weight * (1 + d)))
    return rank, sign, lookup, cuts.index(Fraction(149)) + 1


@lru_cache(maxsize=8)
def adverse_limit(n, looks):
    """Invert the one-sided binomial test with spending over planned looks."""
    levels = binom.cdf(np.arange(n + 1), n, RISK_MARGIN)
    return int(np.count_nonzero(levels <= ALPHA / (ROUNDS * looks))) - 1


def panels(rng, d, delta, risk, risk_given_loss):
    """One independent stream per replication. Rows with different true effects
    share a marginal new-adverse probability. Adverse wins are impossible.
    """
    delta = np.asarray(delta)
    if delta.ndim != 1 or not 0 < d < 1 or np.any(abs(delta) > d):
        raise ValueError("impossible lift or discordance")
    p_win = (d + delta) / 2
    p_loss_harm = (d - delta) / 2 * risk_given_loss
    p_tie_harm = risk - p_loss_harm
    if not 0 <= risk_given_loss <= 1 or np.any((p_tie_harm < 0) | (p_tie_harm > 1 - d)):
        raise ValueError("impossible risk coupling")
    u = rng.random((len(delta), 3 * BLOCK))
    w = np.cumsum(u < p_win[:, None], axis=1, dtype=np.int16)
    loss = np.cumsum(u < d, axis=1, dtype=np.int16) - w
    added = ((u >= (d - p_loss_harm)[:, None]) & (u < (d + p_tie_harm)[:, None]))
    where = slice(BLOCK - 1, None, BLOCK)
    rank, sign, _, _ = tables()
    peak = np.maximum.accumulate(rank[w, loss], axis=1)[:, where].copy()
    harms = np.cumsum(added, axis=1, dtype=np.int16)[:, where].copy()
    wins, losses = w[:, where], loss[:, where]
    return peak, sign[wins, losses], wins > losses, harms


def decide(plan, data, tested, accepted, remaining):
    """Batched conditional tests. Never consult a prefix beyond the current look.

    remaining is in *blocks*. Unused, unopened blocks stay in the shared pool.
    The caller counts a test only when it actually takes at least one block.
    """
    peak, sign, positive, harms = data
    _, _, lookup, legacy = tables()
    if np.any((accepted > tested) | (tested >= ROUNDS) | (accepted < 0)):
        raise ValueError("invalid history")
    levels = ALPHA * GAMMA[tested] * (1 + accepted)
    needed = lookup[tested, accepted if plan.rule == "elond" else 0]
    active = remaining >= (plan.blocks if plan.fixed else 1)
    used = np.zeros(len(tested), dtype=int)
    deployed = np.zeros(len(tested), dtype=bool)
    crossed = np.zeros(len(tested), dtype=bool)
    for b in range(1, plan.blocks + 1):
        if plan.fixed and b < plan.blocks:
            continue
        take = active & (remaining >= b)
        used[take] = b
        j = b - 1
        if plan.fixed:
            level = levels if plan.rule == "sign_lond" else ALPHA / ROUNDS
            hit = sign[:, j] <= level
        else:
            hit = peak[:, j] >= (legacy if plan.rule == "legacy" else needed)
        crossed |= take & hit
        deploy = take & hit & positive[:, j]
        if plan.risk:
            limit = adverse_limit(BLOCK * b, 1 if plan.fixed else plan.blocks)
            deploy &= harms[:, j] <= limit
        deployed |= deploy
        active &= ~deploy
        if plan.futility:
            active &= positive[:, j]
    return crossed, deployed, used


def exact_cross(d, delta, cap, threshold):
    """Independent first-hit recursion, integrating over Binomial(cap, d).

    Conditional on a discordance the win probability is (d + delta)/(2d).
    This checks evidence only, before risk, futility and allocation effects.
    """
    p = (d + delta) / (2 * d)
    alive = np.ones(1)
    cumulative = 0.0
    prob = 0.0
    weights = binom.pmf(np.arange(cap + 1), cap, d)
    for n, states in enumerate(evidence._grid(cap)[1:], 1):
        alive = np.r_[alive * (1 - p), 0] + np.r_[0, alive * p]
        hit = np.array([a >= threshold * b for a, b in states])
        cumulative += alive[hit].sum()
        alive[hit] = 0
        prob += weights[n] * cumulative
    return float(prob)
