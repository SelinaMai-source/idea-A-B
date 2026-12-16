"""Repeated two-agent handoff on a 5 by 5 Manhattan grid."""

import numpy as np
from embodied_shared.core import task_context


def grid(split, seed):
    d = task_context(split, seed)
    task = d["p"].argmax(1)
    x, y = task % 5, 1 + task // 3
    direct = x + y
    partner = 8 - x - y
    # Distances determine the local benefit of yielding the central corridor.
    return 0.45 + 0.35 * d["confidence"] + 0.025 * (partner - direct)


def build(seed, split, hard, params):
    return dict(train=grid("train", seed), reward=grid(split, seed), hard=hard)


def follower(theta, policy, rho, eta):
    optimum = (eta * policy + theta) / (eta + 1)
    return (1 - rho) * theta + rho * optimum


def payoff(a, theta, benefit):
    return 1 + benefit * a - 0.5 * a**2 - 0.9 * theta**2 - 0.2 * theta * (1 - a)


def evaluate(d, policy, history, c):
    theta = 0.05
    points = []
    drift = []
    for benefit in d["reward"]:
        points.append(payoff(policy, theta, benefit))
        if d["hard"]:
            theta = follower(theta, policy, c["rho"], c["eta"])
        drift.append(max(0, theta - 0.05))
    stable = [
        t
        for t in range(1, len(history))
        if max(abs(x - policy) for x in history[t:]) < 0.005
    ]
    return dict(
        joint_welfare=np.mean(points),
        exploitation_drift=np.mean(drift),
        convergence_steps=min(stable, default=len(history)),
        constraint_violation=max(0.0, max(drift) - c["limit"]),
        concession=policy,
    )
