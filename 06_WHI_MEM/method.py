import numpy as np
from functools import lru_cache
from .env_data import top, simulate


def ou(var, rate):
    return 1 - (1 - var) * np.exp(-2 * rate)


def em(mix, age, changed, step):
    probs = [(1 - np.exp(-2 * r * age)) / 2 for r in [0.005, 0.6]]
    slow, fast = [np.where(changed, p, 1 - p) for p in probs]
    z = mix * fast / (mix * fast + (1 - mix) * slow + 1e-12)
    return (1 - step) * mix + step * z


def index(var, rate, value, cost, gamma, slope):
    return value * var * (1 - gamma * np.exp(-2 * rate)) / (cost + gamma * slope)


@lru_cache(None)
def subsidy(rate, gamma):
    # Discretized single-arm reset model. Rows index passive subsidies.
    grid = np.linspace(0, 1, 41)
    s = np.linspace(0, 3, 121)[:, None]
    successor = np.rint(40 * ou(grid, rate)).astype(int)
    value = np.zeros((len(s), len(grid)))
    for _ in range(145):
        active = gamma * value[:, [2]]
        passive = s - grid + gamma * value[:, successor]
        value = np.maximum(active, passive)
    return s[(passive >= active).argmax(0), 0]


def run(d, c, corrected, ablated):
    def rule(v, age, strength, var, mix, seen, changed, confidence):
        mix = np.where(seen, em(mix, age, changed, c["em_rate"]), mix)
        rate = 0.005 + 0.595 * mix
        if ablated:
            rate = np.full_like(rate, rate.mean())
        var = np.where(seen, 0.05, ou(var, rate))
        gamma = c["gamma"]
        score = index(var, rate, v, 1.0, gamma, 0.1)
        if corrected:
            for code in np.unique(np.rint(20 * rate)):
                loc = np.rint(20 * rate) == code
                score[loc] = (
                    v[loc]
                    * subsidy(code / 20, gamma)[np.rint(40 * var[loc]).astype(int)]
                )
        ctx = top(score, c["capacity"])
        probe_score = np.where(seen, 0.0, score / (1.5 + confidence))
        probe = top(probe_score, c["probes"]) & (probe_score > c["threshold"])
        return ctx, probe, var, mix

    return simulate(d, c, rule)
