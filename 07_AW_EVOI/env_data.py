import numpy as np
from embodied_shared.core import stream, normal, entropy


def build(seed, split, hard, params):
    _, p, y, _ = stream(split, seed, "short")
    rng = np.random.default_rng(seed)
    return dict(
        p=normal(p[:, :7]),
        y=y,
        stressed=(rng.random(len(y)) < 0.65) & hard,
        uniform=rng.random((len(y), 2)),
    )


def questions(b):
    top = b.argmax()
    binary = (np.arange(len(b)) == top).astype(int)
    probe = np.isin(np.arange(len(b)), [3, 4, 5]).astype(int)
    return [np.eye(len(b)), np.eye(2)[binary], 0.1 + 0.8 * np.eye(2)[probe]]


def costs(stressed):
    return np.array([3.0 if stressed else 1.0, 0.55 if stressed else 0.45, 0.35])


def play(d, c, decision):
    stats = []
    for p, y, stress, draws in zip(d["p"], d["y"], d["stressed"], d["uniform"]):
        b = p.copy()
        cost = costs(stress)
        spent = 0.0
        gain = 0.0
        exit_task = False
        count = 0
        for draw in draws:
            qs = questions(b)
            q = decision(b, qs, cost, c["budget"] - spent, stress, count)
            if q is None:
                break
            count += 1
            spent += cost[q]
            if spent > c["budget"]:
                exit_task = True
                break
            outcome = min(np.searchsorted(qs[q][y].cumsum(), draw), qs[q].shape[1] - 1)
            new = normal(b * qs[q][:, outcome])
            gain += entropy(b) - entropy(new)
            b = new
        stats.append([b.argmax() == y and not exit_task, gain, spent, exit_task, count])
    success, info, friction, dropout, count = np.mean(stats, 0)
    return dict(
        success=success,
        info_per_cost=info / max(friction, 1e-12),
        dropout=dropout,
        questions=count,
        friction=friction,
    )
