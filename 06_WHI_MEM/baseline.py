import numpy as np
from .env_data import simulate, top


def run(name, d, c):
    def rule(v, age, strength, var, mix, seen, changed, confidence):
        elapsed = np.where(seen, 0, age)
        recency = np.exp(-elapsed / 8)
        if name == "MemoryBank":
            score = np.exp(-elapsed / strength)
        elif name == "Generative-Agents":
            score = recency + v / v.max() + confidence
        elif name == "RAG-Recency":
            score = recency * (0.5 + 0.5 * confidence)
        else:
            raise KeyError(name)
        return top(score, c["capacity"]), np.zeros_like(seen), var, mix

    return simulate(d, c, rule)
