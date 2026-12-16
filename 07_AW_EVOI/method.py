import numpy as np
from .env_data import play, questions


def evoi(b, q):
    return (b[:, None] * q).max(0).sum() - b.max()


def tree_gain(b, q, cost, remaining):
    joint = b[:, None] * q
    value = evoi(b, q)
    for column in joint.T:
        prob = column.sum()
        if prob < 1e-12:
            continue
        posterior = column / prob
        value += prob * max(
            [0.0]
            + [
                evoi(posterior, other)
                for other, k in zip(questions(posterior), cost)
                if k <= remaining
            ]
        )
    return value


def run(d, c, corrected, ablated):
    def decide(b, qs, cost, budget, stress, count):
        actual = np.ones_like(cost) if ablated else cost
        values = []
        for q, k in zip(qs, actual):
            gain = (
                tree_gain(b, q, actual, budget - k)
                if corrected and count == 0
                else evoi(b, q)
            )
            values.append(gain / k ** c["alpha"] if k <= budget else -np.inf)
        return (
            int(np.argmax(values))
            if max(values) >= c["threshold"] * (1 + 0.2 * stress)
            else None
        )

    return play(d, c, decide)
