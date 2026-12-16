import numpy as np
from .env_data import evaluate


def attributes(e, ref):
    age = np.maximum(e["end"][:, None] - np.arange(e["a"].shape[1]), 0)
    suggestion = ref[2 * e["critical"] + e["a"], 0]
    return np.stack(
        [
            e["a"] * suggestion,
            1 / (1 + age),
            e["critical"],
            e["a"],
            e["a"] * e["critical"],
        ],
        -1,
    )


def run(name, d, c):
    e = d["ev"]
    z = attributes(e, d["reflection"])
    if name == "Reflexion":
        # Finite memory of language critiques with recency-weighted retrieval.
        score = z[:, :, 0] * z[:, :, 1]
    elif name == "Retroformer":
        tr = d["train"]
        x = attributes(tr, d["reflection"])
        # Train a retrospective selector by the expected replay reward.
        gains = (x[:, :, -1] > 0).astype(float) * (-tr["reward"][:, None])
        w = np.zeros(x.shape[-1])
        for _ in range(40):
            logits = np.where(tr["valid"], x @ w, -1e8)
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            w += 0.3 * (
                x * (p * (gains - (p * gains).sum(1, keepdims=True)))[:, :, None]
            ).sum(1).mean(0)
        score = z @ w
    elif name == "Monte-Carlo":
        score = c["gamma"] ** (e["end"][:, None] - np.arange(e["a"].shape[1]))
    else:
        raise KeyError(name)
    chosen = np.where(e["valid"], score, -np.inf).argmax(1)
    i = np.arange(len(chosen))
    return evaluate(
        d, chosen, d["reflection"][2 * e["critical"][i, chosen] + e["a"][i, chosen], 0]
    )
