"""T1 simulator and an import of the verified upstream T2 environment."""

import ast
import importlib.util
import json
import sys
from functools import cached_property, lru_cache
import numpy as np
import torch
from psr.envs.chunk import execute_chunk
from psr.utils import ROOT, sha256
from .common import C, digest

GRID_PATH = "gridworld/utils/gridworld.py"


def target(obs):
    return 0.6 * obs[..., ::2] + 0.2 * torch.sin(torch.pi * obs[..., 1::2])


@torch.no_grad()
def T1_reward(obs, raw):
    return -(raw[:, :2].clamp(-1, 1) - target(obs)[:, None]).square().mean((1, 2))


def contexts(count, gen):
    return torch.rand(count, 4, generator=gen) * 2 - 1


def demonstrations():
    gen = torch.Generator().manual_seed(C["bc_seed"])

    def sample(n):
        x = contexts(n, gen)
        a = 0.5 * target(x)[:, None] + 0.1 * torch.randn(n, 4, 2, generator=gen)
        return x, a

    return (*sample(4096), *sample(1024))


@lru_cache(maxsize=1)
def grid_class():
    lock = json.loads((ROOT / "third_party.lock.json").read_text())["fpo"]
    p = ROOT / "cache/fpo" / GRID_PATH
    if sha256(p) != lock["files"][GRID_PATH]:
        raise ValueError("Pinned GridWorld source hash mismatch")
    # Keep upstream reset and step verbatim. Delete only the rendering setup
    # statements in the constructor; close then needs no Matplotlib handle.
    tree = ast.parse(p.read_text(), filename=str(p))
    grid = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GridWorldEnv"
    )
    init = next(
        n for n in grid.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    start = next(i for i, n in enumerate(init.body) if ast.unparse(n) == "plt.ion()")
    assert [ast.unparse(n) for n in init.body[start : start + 5]][-1] == "self.reset()"
    del init.body[start : start + 4]
    name = "_psr_cpu_gate_pinned_gridworld"
    mod = importlib.util.module_from_spec(
        importlib.util.spec_from_loader(name, loader=None)
    )
    sys.modules[name] = mod
    exec(compile(tree, str(p), "exec"), mod.__dict__)
    return mod.GridWorldEnv


@lru_cache(maxsize=1)
def grid_configuration():
    source = sys.modules[grid_class().__module__]

    class CachedTwoWalls(source.TwoWallsConfig):
        # Share immutable upstream properties. Compute the exact same map once.
        @cached_property
        def goal_cells(self):
            return frozenset(super().goal_cells)

        @cached_property
        def initial_cells(self):
            return frozenset(super().initial_cells)

        @cached_property
        def reward_map(self):
            value = super().reward_map
            value.setflags(write=False)
            return value

    return CachedTwoWalls()


class Grid:
    def __init__(self, seed):
        self.env = grid_class()(config=grid_configuration(), max_steps=100)
        self.obs = self.env.reset(seed=seed)[0]

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        return (
            obs,
            reward,
            term,
            trunc,
            dict(info, success=reward == self.env.config.goal_threshold),
        )

    def chunk(self, actions, remaining=None, K=2):
        result = execute_chunk(
            self, actions, K=K, gamma=C["gamma"], remaining=remaining
        )
        self.obs = (
            self.env.reset()[0]
            if result.terminated or result.truncated
            else result.observation
        )
        return result

    def state(self):
        return dict(
            pos=self.env.pos.copy(),
            steps=self.env.steps,
            rng=self.env.np_random.bit_generator.state,
        )

    def restore(self, state):
        self.env.pos = state["pos"].copy()
        self.env.steps = state["steps"]
        self.env.np_random.bit_generator.state = state["rng"]
        self.obs = self.env._get_obs()


def task_hash(task):
    return digest(
        {
            "task": task,
            "task_source": sha256(__file__),
            "pinned_grid_sha": sha256(ROOT / "cache/fpo" / GRID_PATH)
            if task == "T2"
            else None,
            "normalization": "T1 uniform [-1,1], T2 upstream subtract center/divide 12",
            "split": "separate BC train/validation RNG draws; stage-disjoint evaluation seeds",
        }
    )


@lru_cache(maxsize=1)
def grid_transitions():
    """Enumerate official transition outcomes after clip/round, for bulk evaluation."""
    env = grid_class()(config=grid_configuration(), max_steps=100)
    n = env.grid_size
    pos = np.empty((n, n, 3, 3, 2), dtype=int)
    reward = np.empty((n, n, 3, 3), dtype=float)
    terminal = np.empty((n, n, 3, 3), dtype=bool)
    for x, y, dx, dy in np.ndindex(n, n, 3, 3):
        env.pos = np.array([x, y], int)
        env.steps = 0
        _, r, term, _, _ = env.step(np.array([dx - 1, dy - 1]))
        pos[x, y, dx, dy] = env.pos
        reward[x, y, dx, dy] = r
        terminal[x, y, dx, dy] = term
    return pos, reward, terminal
