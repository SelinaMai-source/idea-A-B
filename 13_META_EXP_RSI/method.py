"""Adaptive task sampling driven by independent improvement per interaction."""

import numpy as np


class Selector:
    def __init__(self, n, rev):
        self.value = np.zeros(n)
        self.loss = np.ones(n)
        self.regret = np.ones(n)
        self.step = [0.4, 0.2, 0.4][rev]
        self.pressure = [1.0, 1.0, 2.0][rev]

    def update(self, i, gain, error, regret, cost, mode):
        scale = 1 if mode == "No-Reset-Cost" else cost**self.pressure
        self.value[i] += self.step * (gain / scale - self.value[i])
        self.loss[i] = max(0.01, error)
        self.regret[i] = max(0.01, regret)
        if mode != "Fixed-Phi":
            self.step = float(
                np.clip(self.step * np.exp(0.1 * np.sign(gain)), 0.05, 0.8)
            )
            self.pressure = float(
                np.clip(self.pressure + 0.04 * (cost - 1.5) * np.sign(-gain), 0.25, 2.5)
            )

    def distribution(self, mode, fixed):
        if mode == "Uniform Random":
            v = np.ones_like(self.loss)
        elif mode == "PAIRED":
            v = self.regret
        elif mode == "PLR":
            v = self.loss
        elif mode == "Fixed-LLM Task Proposer":
            v = fixed
        elif mode == "Fixed-Phi":
            v = 1 + self.loss
        else:
            v = np.exp(np.clip(12 * self.value, -3, 3))
        return 0.1 / len(v) + 0.9 * v / v.sum()
