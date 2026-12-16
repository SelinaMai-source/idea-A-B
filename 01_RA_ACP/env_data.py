import numpy as np
from embodied_shared.core import stream


def build(seed, split, hard, params):
    x, p, y, g = stream(split, seed)
    n = len(y)
    phase = np.arange(n) * 4 // n
    if hard:
        for i, kind in [(1, "short"), (2, "refuse")]:
            xx, pp, _, gg = stream(split, seed, kind)
            assert np.array_equal(g, gg)
            mask = phase == i
            x[mask] = xx[mask]
            p[mask] = pp[mask]
        y[phase == 2] = 7
    _, cal, labels, _ = stream("train", seed)
    return dict(p=p, y=y, phase=phase, cal=cal, labels=labels, features=x)


def quantile(scores, alpha):
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return 1.0 if rank > len(scores) else np.sort(scores)[rank - 1]


def measure(d, sets, c):
    hit = sets[np.arange(len(sets)), d["y"]]
    miss = 1.0 - hit
    w = c["window"]
    deviation = abs(np.convolve(miss, np.ones(w) / w, "valid") - c["alpha"])
    return dict(
        window_deviation=deviation.mean(),
        worst_regime_error=max(miss[d["phase"] == k].mean() for k in range(4)),
        help_rate=np.mean(sets.sum(1) != 1),
        success=hit.mean(),
        mean_set_size=sets.sum(1).mean(),
    )
