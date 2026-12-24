"""Seeded, state-based OGBench Cube environment and physical drift."""

from dataclasses import replace
from functools import cached_property
from pathlib import Path
import hashlib

import gymnasium as gym
import mujoco
import numpy as np
import ogbench
from ogbench.manipspace.envs.cube_env import CubeEnv

from replay import FIELDS

DATASETS = {
    "cube-single-play-v0.npz": "80f3b6fd27f4f9d9e9eb6f0d07d6951559012f45b1e15ea4046ef8ecd8d3684e",
    "cube-single-play-v0-val.npz": "96d07401bdebdc3f0ea6d56ed1333863e0962f441483adc2c43b83105046eb00",
}


def load_data(name, directory):
    directory = Path(directory).expanduser()
    ogbench.download_datasets(["cube-single-play-v0"], dataset_dir=str(directory))
    for filename, expected in DATASETS.items():
        with (directory / filename).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Dataset checksum mismatch for {filename}")
    env, train, _ = ogbench.make_env_and_datasets(name, dataset_dir=str(directory))
    env.close()
    out = {k: np.asarray(train[k], dtype=np.float32) for k in FIELDS}
    out["actions"] = np.clip(out["actions"], -1 + 1e-5, 1 - 1e-5)
    return out


class SeededCube(CubeEnv):
    # OGBench 1.1.0 normally creates a fresh Box on every access. Two random
    # actions are sampled internally during reset, so seed a persistent Box.
    @cached_property
    def action_space(self):
        return super().action_space


class World:
    def __init__(self, name):
        spec = gym.spec(name.replace("-play-", "-"))
        self.env = gym.make(replace(spec, entry_point=SeededCube))
        self.reset(0)
        self.model = self.env.unwrapped.model
        self.body = self.model.body("object_0")
        self.mass = self.body.mass.copy()
        self.inertia = self.body.inertia.copy()
        self.factor = 1.0

    def set_mass(self, factor):
        if factor != self.factor:
            self.body.mass[:] = self.mass * factor
            self.body.inertia[:] = self.inertia * factor
            mujoco.mj_setConst(self.model, self.env.unwrapped.data)
            self.factor = factor

    def reset(self, seed):
        self.env.action_space.seed(seed)
        obs, _ = self.env.reset(seed=seed)
        return obs.astype(np.float32)

    def step(self, action):
        if not np.isfinite(action).all():
            raise FloatingPointError("non-finite action")
        obs, reward, terminated, truncated, info = self.env.step(action.copy())
        return obs.astype(np.float32), float(reward), terminated, truncated, bool(info["success"])

    def close(self):
        self.env.close()
