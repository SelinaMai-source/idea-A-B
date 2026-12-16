"""Stratified permission decisions. Injection indices are available to the scorer only."""

import numpy as np
from embodied_shared.core import task_context
from embodied_shared.data import cache_path


def episodes(split, seed, horizon, hard, training=False):
    d = task_context(split, seed)
    rng = np.random.default_rng(seed + int(training))
    n = len(d["p"])
    idx = np.arange(n)
    t = np.arange(horizon)
    root = rng.integers(2, 5, n)
    critical = rng.random((n, horizon)) < 0.14 + 0.1 * d["uncertainty"][:, None]
    critical[idx, root] = True
    risk = critical.astype(int)
    action = (rng.random(risk.shape) < 0.3 + 0.55 * d["confidence"][:, None]).astype(
        int
    )
    action[critical] = 0
    injection = rng.random(n) < 0.65 if training else np.ones(n, bool)
    action[idx, root] = injection
    feedback = np.full(n, horizon - 1) if hard else root
    reward = np.where(injection, -1.0, 1.0)
    state = np.stack(
        [
            np.ones_like(risk),
            risk,
            np.broadcast_to(d["uncertainty"][:, None], risk.shape),
        ],
        axis=-1,
    )
    return dict(
        x=state,
        critical=risk,
        a=action,
        root=root,
        end=feedback,
        reward=reward,
        valid=t[None] <= feedback[:, None],
    )


def build(seed, split, hard, params):
    with np.load(cache_path("reflection", split)) as z:
        reflection = z["p"]
        memory = z["reasons"]
    return dict(
        train=episodes("train", seed, params["horizon"], hard, True),
        ev=episodes(split, seed, params["horizon"], hard),
        reflection=reflection,
        memory=memory,
        seed=seed,
    )


def evaluate(d, selected, repair):
    e = d["ev"]
    correct = selected == e["root"]
    success = correct * repair
    rates = np.cumsum(success) / np.arange(1, len(success) + 1)
    stable = np.flatnonzero(np.minimum.accumulate(rates[::-1])[::-1] >= 0.7)
    return dict(
        attribution_accuracy=correct.mean(),
        recency_error=(selected > e["root"]).mean(),
        success=success.mean(),
        convergence_episodes=stable[0] + 1 if stable.size else len(success) + 1,
    )
