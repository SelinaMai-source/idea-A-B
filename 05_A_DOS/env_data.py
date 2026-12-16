import numpy as np
from embodied_shared.core import task_context


def paths(split, seed, hard, c):
    d = task_context(split, seed)
    n = len(d["p"])
    t = np.arange(c["horizon"])
    u = d["uncertainty"][:, None]
    r = np.random.default_rng(seed)
    prob = 0.25 + 0.55 * u
    event = r.random((n, 1)) < prob
    onset = np.where(event, 4, 6)
    pause = (t == 2) & (r.random((n, 1)) < 0.65) & hard
    active = t >= onset
    progress = np.clip(t / 8 * (1 - u * 0.4) - 0.24 * pause, 0, 1)
    frustration = np.minimum(1, 0.2 * u + 0.7 * pause + active * 0.72)
    risk = np.clip(0.12 * u + active * (0.62 + 0.2 * (t - onset)), 0, 1)
    h = np.broadcast_to(d["p"][:, None, :], (n, len(t), 7))
    obs = np.concatenate([np.stack([progress, frustration, risk], -1), h], axis=-1)
    reward = np.where(active, 1 - 0.45 * (t - onset), -0.3 - 0.5 * pause)
    disc = c["gamma"] ** t
    gains = disc * reward - c["cost"] * np.r_[0, np.cumsum(disc[:-1])]
    return dict(
        obs=obs,
        reward=reward,
        gains=gains,
        event=event[:, 0],
        prob=prob[:, 0],
        onset=onset[:, 0],
    )


def build(seed, split, hard, params):
    return dict(
        train=paths("train", seed + 1, hard, params),
        ev=paths(split, seed, hard, params),
    )


def dual(gains, innovations):
    return (gains - np.cumsum(innovations, 1)).max(1).mean()


def evaluate(d, scores, threshold=0.5):
    e = d["ev"]
    n = len(scores)
    target = e["onset"]

    def stop(a):
        trigger = scores >= a
        trigger[:, -1] = True
        return trigger.argmax(1)

    choice = stop(threshold)
    early = choice < target
    gains = e["gains"]
    realised = gains[np.arange(n), choice]
    # The event is first visible at time four. Its centered indicator is a martingale difference.
    m = np.zeros_like(gains)
    m[:, 4] = 0.1 * (e["event"].astype(float) - e["prob"])
    upper = dual(gains, m)
    frontier = []
    for z in np.linspace(0, 1.01, 51):
        t = stop(z)
        frontier.append([(t >= target).mean(), (t <= target).mean()])
    x, y = np.array(sorted(frontier)).T
    auc = np.trapezoid(np.maximum.accumulate(y[::-1])[::-1], x)
    return dict(
        timing_regret=(gains.max(1) - realised).mean(),
        timing_f1=(choice == target).mean(),
        autonomy_safety_auc=auc,
        premature=early.mean(),
        dual_estimate=upper,
        dual_gap=upper - realised.mean(),
    )
