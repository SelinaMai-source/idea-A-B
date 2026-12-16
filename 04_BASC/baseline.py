import numpy as np
from .env_data import evaluate, payoff, follower
from embodied_shared.core import softmax


def population(name, benefits):
    agents = np.linspace(0.05, 0.95, 7)
    snapshots = [agents.copy()]
    for t in range(24):
        entropy_gradient = np.log((1 - agents.mean()) / agents.mean())
        agents = np.clip(
            agents
            + 0.06
            * (
                benefits[t]
                - agents
                + 0.2 * agents
                + (0.5 * entropy_gradient if name == "MEP" else 0)
            ),
            0.01,
            0.99,
        )
        if t in (10, 23):
            snapshots.append(agents.copy())
    return np.concatenate(snapshots)


def run(name, d, c):
    pop = population(name, d["train"])
    theta = 0.05
    p = 0.5
    history = []
    for t, b in enumerate(np.array_split(d["train"], c["steps"])):
        reward = b.mean()
        if name == "Myopic-PPO":
            # Exact expectation of the clipped one-step Bernoulli surrogate.
            old = p
            advantage = payoff(1, theta, reward) - payoff(0, theta, reward)
            for _ in range(3):
                ratios = np.array([p / old, (1 - p) / (1 - old)])
                adv = np.array([(1 - old) * advantage, -old * advantage])
                active = ((adv >= 0) & (ratios <= 1.2)) | ((adv < 0) & (ratios >= 0.8))
                grad = np.dot([1, -1], adv * active)
                p = np.clip(p + 0.12 * grad * p * (1 - p), 0.001, 0.999)
            theta = follower(theta, p, c["rho"], c["eta"]) if d["hard"] else theta
        else:
            values = payoff(p, pop, reward)
            if name == "FCP":
                weights = np.ones(len(pop)) / len(pop)
            elif name == "MEP":
                weights = softmax(-3 * values)
            elif name == "COLE":
                # Preference graph of best responses in the evolving population.
                matrix = payoff(pop[:, None], pop[None, :], reward)
                degree = np.bincount(matrix.argmax(0), minlength=len(pop))
                weights = softmax(-values - 0.2 * degree)
                if t % 10 == 9:
                    pop = np.append(pop, p)
            p = np.clip(
                p + 0.12 * (reward - p + 0.2 * weights @ pop[: len(weights)]), 0, 1
            )
        history.append(p)
    return evaluate(d, p, history, c)
