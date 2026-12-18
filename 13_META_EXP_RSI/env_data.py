"""Official authored layout splits and native observations for policy learning."""

from collections import deque

import gymnasium as gym
import minigrid  # noqa: F401  Official environment registration.
import numpy as np
import torch

from realv2.panel.kitchen import DIM  # noqa: F401  Shared kitchen feature size.
from suite3.stop import cook
from suite4.worlds import kitchen

TRAIN = [
    "MiniGrid-Empty-Random-5x5-v0",
    "MiniGrid-SimpleCrossingS9N1-v0",
    "MiniGrid-Empty-6x6-v0",
    "cramped_room",
    "asymmetric_advantages",
]
VALID = ["MiniGrid-SimpleCrossingS9N2-v0", "coordination_ring"]
DEV = ["MiniGrid-Empty-8x8-v0", "counter_circuit"]
TRANSFER = [
    "MiniGrid-FourRooms-v0",
    "MiniGrid-SimpleCrossingS11N5-v0",
    "forced_coordination",
]


def expert(env):
    # Shortest passable navigation path for supervision on training layouts only.
    start = tuple(env.agent_pos)
    todo = deque([(start, None)])
    known = {start}
    while todo:
        (x, y), initial = todo.popleft()
        obj = env.grid.get(x, y)
        if obj is not None and obj.type == "goal":
            turn = (initial - env.agent_dir) % 4
            return 2 if turn == 0 else (0 if turn == 3 else 1)
        for idx, (dx, dy) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
            q = x + dx, y + dy
            if q in known or not (0 <= q[0] < env.width and 0 <= q[1] < env.height):
                continue
            dest = env.grid.get(*q)
            if dest is None or dest.can_overlap():
                known.add(q)
                todo.append((q, idx if initial is None else initial))
    raise ValueError("unreachable goal")


def rollout(j, name, model, seed, train=False):
    rng = np.random.default_rng(seed)
    x = []
    y = []
    if name.startswith("MiniGrid"):
        env = gym.make(name)
        try:
            obs, _ = env.reset(seed=seed)
            for step in range(env.spec.max_episode_steps or env.unwrapped.max_steps):
                u = env.unwrapped
                feature = np.r_[
                    obs["image"].astype(float).ravel() / 10,
                    np.eye(4)[obs["direction"]],
                    np.array(u.agent_pos) / [u.width, u.height],
                ].astype("float32")
                x.append(feature)
                if train:
                    y.append(expert(u))
                action = int(model(torch.from_numpy(feature)).detach().argmax())
                if train and rng.random() < 0.55:
                    action = y[-1]
                obs, r, end, trunc, _ = env.step(action)
                if end or trunc:
                    break
            return float(r > 0), len(x), x, y
        finally:
            env.close()
    kit, h = kitchen(j, name)
    env = cook.OvercookedEnv.from_mdp(kit.mdp, horizon=400, info_level=0)
    for t in range(400):
        desc = kit.describe(env.state, 0)
        x.append(desc[0])
        if train:
            y.append(kit.teacher(env.state, desc, rng))
        own = cook.sample(model(torch.from_numpy(x[-1])).detach().numpy(), rng.random())
        if train and rng.random() < 0.55:
            own = y[-1]
        other = cook.sample(h(cook.human_input(kit, env.state, 1)), rng.random())
        env.step((cook.Action.ALL_ACTIONS[own], cook.Action.ALL_ACTIONS[other]))
    return float(sum(map(len, env.game_stats["soup_delivery"])) > 0), len(x), x, y
