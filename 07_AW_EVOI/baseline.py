import numpy as np
from embodied_shared.core import entropy
from .env_data import play


def run(name, d, c):
    def decide(b, questions, cost, budget, stress, count):
        if name == "Max-Entropy":
            if entropy(b) < 0.25:
                return None
            return int(np.argmax([entropy(b @ q) - b @ entropy(q) for q in questions]))
        if name == "DialFRED":
            values = [(b[:, None] * q).max(0).sum() - b.max() - 0.08 for q in questions]
            return int(np.argmax(values)) if max(values) > 0 else None
        if name == "KnowNo-Ask":
            return 1 if (b >= 0.1).sum() != 1 else None
        raise KeyError(name)

    return play(d, c, decide)
