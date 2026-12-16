import numpy as np
from embodied_shared.core import task_context


def build(seed, split, hard, params):
    d = task_context(split, seed)
    rng = np.random.default_rng(seed)
    n = 16
    h = params["episodes"]
    people = len(d["p"]) // n
    confidence = d["confidence"][: people * n].reshape(people, n)
    v = np.r_[np.full(3, 5.0), np.full(4, 1.8), np.ones(9)] * (0.8 + 0.4 * confidence)
    signal = rng.random((h, people, n))
    prob = np.r_[np.full(3, 0.02), np.full(4, 0.16), np.full(9, 0.76 if hard else 0.06)]
    visible = signal < prob
    flip = (
        rng.random(signal.shape) < np.r_[np.zeros(3), np.full(4, 0.12), np.full(9, 0.5)]
    )
    flip[0] = False
    truth = (np.cumsum(flip, 0) + (confidence > 0.6)) % 2
    return dict(v=v, visible=visible, truth=truth, confidence=confidence)


def top(scores, budget):
    assert 0 <= budget <= scores.shape[-1]
    idx = np.argsort(-scores, axis=1, kind="stable")[:, :budget]
    keep = np.zeros_like(scores, bool)
    np.put_along_axis(keep, idx, True, axis=1)
    return keep


def simulate(d, c, rule):
    truth = d["truth"]
    v = d["v"]
    state = truth[0].copy()
    age = np.zeros_like(v)
    strength = np.ones_like(v)
    var = 0.2 * np.ones_like(v)
    mix = 0.5 * np.ones_like(v)
    lag = np.zeros_like(v)
    stats = []
    delays = []
    for t, row in enumerate(truth):
        seen = d["visible"][t]
        age += 1
        pending = row != state
        lag = np.where(pending, lag + 1, 0)
        use, probe, var, mix = rule(
            v, age, strength, var, mix, seen, (row != state) & seen, d["confidence"]
        )
        assert np.all(use.sum(1) <= c["capacity"]) and np.all(
            probe.sum(1) <= c["probes"]
        )
        refreshed = probe | seen
        delays.extend((lag - 1)[pending & refreshed].tolist())
        state[refreshed] = row[refreshed]
        age[refreshed] = 0
        var[refreshed] = 0.05
        strength[refreshed] += 1
        correct = use & (state == row)
        stats.append(
            [
                correct[:, :7].mean(),
                1 - correct[:, :3].mean(),
                probe.sum(1).mean(),
                (pending & ~refreshed).mean(),
            ]
        )
    recall, forgot, probes, stale = np.mean(stats, 0)
    return dict(
        long_recall=recall,
        taboo_forgetting=forgot,
        bwt=stats[0][1] - stats[-1][1],
        adaptation_lag=np.mean(delays) if delays else 0.0,
        probes=probes,
        stale_rate=stale,
    )
