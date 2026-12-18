"""Bayesian online filtering with a Gaussian mean prior and fixed observation variance."""

import numpy as np
from scipy.special import softmax


class RunLength:
    def __init__(self, dimension, hazard=0.15):
        self.hazard = hazard
        self.probs = np.array([1.0])
        self.precision = np.array([1.0])
        self.means = np.zeros((1, dimension))

    def update(self, obs):
        x = np.asarray(obs)
        # A new segment draws from the prior predictive. Continuations use their own sufficient statistics.
        means = np.vstack([np.zeros_like(x), self.means])
        precision = np.r_[1.0, self.precision]
        priors = np.r_[self.hazard, (1 - self.hazard) * self.probs]
        var = 1 + 1 / precision
        lp = np.log(np.maximum(priors, 1e-300)) - 0.5 * (
            len(x) * np.log(var) + np.square(means - x).sum(1) / var
        )
        self.probs = softmax(lp)
        self.means = (means * precision[:, None] + x) / (precision[:, None] + 1)
        self.precision = precision + 1
        entropy = -np.dot(self.probs, np.log(self.probs.clip(1e-30))) / np.log(
            len(self.probs)
        )
        return float(self.probs[0]), float(entropy)


def route(x, centres, current, change, uncertainty, rev):
    distances = np.linalg.norm(np.asarray(centres) - x, axis=1)
    nearest = int(distances.argmin())
    if distances[nearest] < 1.1:
        key = nearest
    elif change > 0.28 or distances[current] > 2:
        key = len(centres)
    else:
        key = current
    fraction = max(0.1, (1 - uncertainty) ** (1.6 if rev == 2 else 1.0))
    return key, fraction
