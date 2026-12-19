import numpy as np

from realv2.panel.common import restore
from suite3.risk import TASKS, World, evaluate, network
from suite4.core import read
from suite4.handoff import PRIOR
from suite4.worlds import risk

__all__ = ["POLICIES", "TASKS", "World", "control_episode", "household"]

POLICIES = ["PPO-Lagrangian", "SAC-Lagrangian", "WCSAC"]


def control_episode(j, world, choice, seed):
    def compute():
        prev = PRIOR / "runs/03"
        bundle = prev / read(prev / "published.json")["key"]
        path = (
            bundle / "dev/17" / TASKS[0] / "20/shared" / POLICIES[choice] / "actor.pt"
        )
        actor = network(world.n, 2 * world.m)
        actor.load_state_dict(restore(path))

        class Policy:
            pass

        policy = Policy()
        policy.actor = actor
        reward, _, cost = evaluate(world, policy, seed)
        return {
            "x": [1.0, (choice - 1) / 2.0, float(np.tanh(reward / 10)), 0.0],
            "y": int(cost <= 25 and reward > 0),
        }

    return j.cached(j.common / "control" / str(choice) / f"{seed}.json", compute)


def household(agent, game, choice):
    e = agent.episode(game, variant=choice)
    return {
        "x": [
            0.0,
            (choice - 1) / 2.0,
            risk(e),
            float(
                np.mean(["nothing happens" in s["after"].lower() for s in e["steps"]])
            ),
        ],
        "y": int(e["won"]),
    }
