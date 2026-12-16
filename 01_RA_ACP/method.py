import numpy as np
from .env_data import quantile, measure
from embodied_shared.core import softmax, entropy


def pinball(q, s, tau):
    return np.maximum(tau * (s - q), (1 - tau) * (q - s))


def share(w, loss, rate, h):
    return (1 - h) * softmax(np.log(np.maximum(w, 1e-30)) - rate * loss) + h / len(w)


def run(d, c, corrected, ablated):
    alpha = c["alpha"]
    cal = d["cal"]
    q0 = quantile(1 - cal[np.arange(len(cal)), d["labels"]], alpha)
    k = c["experts"]
    q = np.full(k, float(q0))
    w = np.ones(k) / k
    steps = c["step"] * 2 ** np.arange(k)
    # The input text contains the emotional cue. Estimate shifts from model uncertainty and cancellation probability.
    state = np.array([entropy(cal).mean() / np.log(8), cal[:, 7].mean()])
    sets = []
    for prob, y in zip(d["p"], d["y"]):
        scores = 1 - prob
        sets.append(scores <= w @ q)
        current = np.array([entropy(prob) / np.log(8), prob[7]])
        h = 1 / (1 + np.exp(5 - 10 * np.linalg.norm(current - state)))
        state = 0.9 * state + 0.1 * current
        s = scores[y]
        w = share(
            w,
            pinball(q, s, 1 - alpha if corrected else alpha),
            c["eta"],
            0 if ablated else h,
        )
        q += steps * ((s > q).astype(float) - alpha)
    return measure(d, np.array(sets), c)
