"""Common state features and training-only demonstrations in the official MDP."""

from collections import deque
from functools import lru_cache
import numpy as np
import torch
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from torch import nn
from .common import save, restore, seed_all
from realv2.core import LAB, digest

DEMOS = 32
DIRS = Direction.ALL_DIRECTIONS
KINDS = (None, "onion", "tomato", "dish", "soup")
# First moves and distances for every station type, including counters.
CUES = (
    "O",
    "T",
    "D",
    "S",
    "empty",
    "onion",
    "tomato",
    "start",
    "cook",
    "ready",
    "drop",
    "get_onion",
    "get_dish",
)
DIM = 2 * len(KINDS) + len(CUES) * 7 + 4


class Kitchen:
    def __init__(self, mdp):
        self.mdp = mdp
        self.floor = set(mdp.get_valid_player_positions())
        self.stations = {k: tuple(mdp.terrain_pos_dict.get(k, [])) for k in "OTDSPX"}
        self.mixed = bool(self.stations["T"])
        self.transfer = set()
        if mdp.layout_name == "forced_coordination":
            self.transfer = {
                p
                for p in self.stations["X"]
                if (p[0] - 1, p[1]) in self.floor and (p[0] + 1, p[1]) in self.floor
            }
        self.paths = lru_cache(maxsize=4096)(self._paths)

    def _paths(self, start, facing, block):
        todo = deque([(start, None, 0)])
        seen = {start}
        paths = {}
        while todo:
            (x, y), a, n = todo.popleft()
            for idx, d in enumerate(DIRS):
                p = x + d[0], y + d[1]
                if p in self.floor:
                    if p not in seen and p != block:
                        seen.add(p)
                        todo.append((p, idx if a is None else a, n + 1))
                else:
                    hit = not n and d == facing
                    pair = (
                        n + 1 + int(not hit),
                        5 if hit else (idx if a is None else a),
                    )
                    paths[p] = min(paths.get(p, (99, 4)), pair)
        return paths

    def describe(self, state, i):
        actor, other = state.players[i], state.players[1 - i]
        held = actor.held_object.name if actor.has_object() else None
        partner = other.held_object.name if other.has_object() else None
        routes = self.paths(actor.position, actor.orientation, other.position)
        costs = {}

        def add(k, p):
            if p in routes:
                costs[k] = min(costs.get(k, (99, 4)), routes[p])

        for k in "OTDS":
            for p in self.stations[k]:
                add(k, p)
        for p in self.stations["P"]:
            s = state.objects.get(p)
            if s is None:
                key = "empty"
            elif s.is_ready:
                key = "ready"
            elif s.is_cooking:
                key = "cook"
            elif self.mixed and len(set(s.ingredients)) == 2 or s.is_full:
                key = "start"
            elif "onion" in s.ingredients:
                key = "onion"
            else:
                key = "tomato"
            add(key, p)
        for p in self.stations["X"]:
            obj = state.objects.get(p)
            if obj is None:
                if not self.transfer or p in self.transfer:
                    add("drop", p)
            elif obj.name in ("onion", "dish"):
                add("get_" + obj.name, p)
        x = np.zeros(DIM, dtype=np.float32)
        x[KINDS.index(held)] = 1
        x[5 + KINDS.index(partner)] = 1
        for j, k in enumerate(CUES):
            if k in costs:
                dist, a = costs[k]
                x[10 + j * 7 + a] = 1
                x[10 + j * 7 + 6] = 1 / dist
        for j, d in enumerate(DIRS):
            x[-4 + j] = int(
                (actor.position[0] + d[0], actor.position[1] + d[1]) == other.position
            )
        return x, costs, held, partner

    def teacher(self, state, info, rng):
        # Only used to collect common demonstrations, never called by a trained actor.
        _, c, held, partner = info

        def move(*keys):
            for k in keys:
                if k in c:
                    return c[k][1]
            return int(rng.integers(5))

        if held == "soup":
            return move("S", "drop")
        if self.transfer and "S" not in c:
            if held:
                return move("drop")
            waiting = sum(obj.name == "onion" for obj in state.objects.values())
            return move("D") if waiting >= 2 or rng.random() < 0.23 else move("O")
        if held == "dish":
            return move("ready", "cook", "drop")
        if held == "onion":
            return (
                move("tomato", "empty", "drop")
                if self.mixed
                else move("onion", "empty", "drop")
            )
        if held == "tomato":
            return move("onion", "empty", "drop")
        if "start" in c:
            return move("start")
        if "ready" in c or "cook" in c:
            return move("get_dish", "D")
        if self.mixed and "onion" in c:
            return move("T")
        if "onion" in c or "tomato" in c or "empty" in c:
            return move("get_onion", "O")
        return int(rng.integers(5))


def net(n):
    return nn.Sequential(
        nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 6)
    )


def demonstrations(layout):
    from pathlib import Path

    path = (
        LAB
        / "runs/04"
        / ("demos-" + digest(Path(__file__).read_text())[:12])
        / (layout + ".pt")
    )
    if not path.exists():
        mdp = OvercookedGridworld.from_layout_name(layout)
        kit = Kitchen(mdp)
        rng = np.random.default_rng(52478)
        seed_all(52478)
        xx, yy, scores = [], [], []
        for j in range(DEMOS):
            env = OvercookedEnv.from_mdp(mdp, horizon=400, info_level=0)
            for t in range(400):
                acts = []
                for i in range(2):
                    z = kit.describe(env.state, i)
                    a = kit.teacher(env.state, z, rng)
                    xx.append(z[0])
                    yy.append(a)
                    if rng.random() < (0.10, 0.18, 0.27, 0.38)[j % 4]:
                        a = int(rng.integers(6))
                    acts.append(Action.ALL_ACTIONS[a])
                _, _, done, inf = env.step(tuple(acts))
            assert done and inf["episode"]["ep_length"] == 400
            scores.append(float(inf["episode"]["ep_sparse_r"]))
        save(path, (torch.from_numpy(np.asarray(xx)), torch.tensor(yy), scores))
    return restore(path)


def warmup(layout, seed):
    x, y, _ = demonstrations(layout)
    seed_all(seed)
    actor = net(DIM)
    opt = torch.optim.AdamW(actor.parameters(), lr=0.002)
    for _ in range(10):
        for b in torch.randperm(len(x)).split(256):
            loss = nn.functional.cross_entropy(actor(x[b]), y[b], label_smoothing=0.035)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return actor.eval()


if __name__ == "__main__":
    import sys

    name = sys.argv[1]
    x, y, scores = demonstrations(name)
    print(name, x.shape, y.bincount().tolist(), np.mean(scores))
