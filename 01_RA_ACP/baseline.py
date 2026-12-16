import numpy as np
from .env_data import quantile, measure
from embodied_shared.core import normal, entropy


def introspect(p, examples, y):
    # Retrieve similar train predictions and reweight by observed action ambiguity.
    distance = ((p[:, None] - examples[None]) ** 2).sum(2)
    idx = np.argsort(distance, axis=1)[:, :12]
    local = np.eye(8)[y[idx]].mean(1)
    weight = entropy(p)[:, None] / np.log(8)
    return normal((1 - weight) * p + weight * local)


def run(name, d, c):
    cal = d["cal"]
    labels = d["labels"]
    p = d["p"]
    if name == "IntroPlan":
        ref, y = cal[:160], labels[:160]
        cal = introspect(cal[160:], ref, y)
        labels = labels[160:]
        p = introspect(p, ref, y)
    q = quantile(1 - cal[np.arange(len(labels)), labels], c["alpha"])
    sets = []
    for row, y in zip(p, d["y"]):
        sets.append(1 - row <= q)
        if name == "ACI":
            q += 0.02 * (float(1 - row[y] > q) - c["alpha"])
    return measure(d, np.array(sets), c)
