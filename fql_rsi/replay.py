"""Sampling policies for a fixed offline dataset and an append-only online buffer."""

import numpy as np

FIELDS = ("observations", "actions", "rewards", "masks", "next_observations")


def decayed_indices(rng, size, count, half_life):
    """Sample integer ages with probabilities proportional to 2**(-age / half_life)."""
    if half_life <= 0 or size < 1:
        raise ValueError("Need a positive half-life and nonempty buffer")
    rate = np.log(2) / half_life
    # Inverse CDF of a truncated geometric distribution, without scanning the buffer.
    age = np.floor(-np.log1p(rng.random(count) * np.expm1(-rate * size)) / rate)
    return np.maximum(0, size - 1 - age.astype(np.int64))


class Replay:
    def __init__(self, offline, capacity):
        self.offline = offline
        self.size = 0
        self.online = {
            key: np.empty((capacity, *offline[key].shape[1:]), dtype=np.float32)
            for key in FIELDS
        }

    def add(self, observation, action, reward, terminated, next_observation):
        # Time limits truncate episodes but do not disable the bootstrap.
        values = (observation, action, reward, 1.0 - float(terminated), next_observation)
        for key, value in zip(FIELDS, values):
            self.online[key][self.size] = value
        self.size += 1

    def sample(self, rng, count, balanced, half_life=None):
        if count % 2 or not self.size:
            raise ValueError("Need an even batch size and at least one online sample")
        n = len(self.offline["rewards"])
        # Drawing the split from a binomial gives uniform sampling from the union.
        n_off = count // 2 if balanced else rng.binomial(count, n / (n + self.size))
        off = rng.integers(n, size=n_off)
        if half_life is None:
            on = rng.integers(self.size, size=count - n_off)
        else:
            on = decayed_indices(rng, self.size, count - n_off, half_life)
        return {
            key: np.concatenate((self.offline[key][off], self.online[key][on]))
            for key in FIELDS
        }
