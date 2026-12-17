import numpy as np
from embodied_shared.core import softmax
from .env_data import heads, measure


def run(name, d, c):
    utility, freq = heads(d)
    logits = np.zeros(3)
    for t in range(c["steps"]):
        p = softmax(logits)
        if name == "Linear-RLHF":
            g = freq @ utility
        elif name == "MaxMin-RLHF":
            g = utility[np.argmin(utility @ p)]
        elif name == "Online-DPO":
            pairs = np.array_split(d["feedback"], c["steps"])[t]
            chosen = pairs.argmax(1)
            other = 3 - chosen
            direction = np.eye(3)[chosen] - np.eye(3)[other]
            g = (direction / (1 + np.exp(direction @ logits))[:, None]).mean(0)
        else:
            raise KeyError(name)
        logits += 0.15 * (g - c["kl"] * logits)
    return measure(d, softmax(logits))
