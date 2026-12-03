"""Development demonstrations and closed-loop simulator adapters."""

import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from psr.utils import ROOT, sha256

from .common import C, CACHE, digest

LIBERO = CACHE / "libero"
DATA = ROOT / "data/core_v5/libero_goal"
LIBERO_OBS = ("ee_states", "gripper_states", "joint_states")


def tasks_for(backend):
    return C["libero_tasks" if backend == "libero_goal" else "fallback_tasks"]


def datasets(task, backend):
    if backend == "libero_goal":
        return [DATA / f"{task}_demo.hdf5"]
    folder = ROOT / "data" / task
    return [p for p in (folder / "train.npz", folder / "val.npz") if p.exists()]


def trajectories(task, backend):
    for path in datasets(task, backend):
        if backend == "libero_goal":
            with h5py.File(path) as f:
                demos = f["data"]
                for name in sorted(
                    demos, key=lambda name: int(name.rsplit("_", 1)[-1])
                ):
                    demo = demos[name]
                    obs = np.concatenate(
                        [demo["obs"][key][()] for key in LIBERO_OBS], axis=-1
                    )
                    yield name, obs, demo["actions"][()]
        else:
            with np.load(path, allow_pickle=False) as f:
                ends = np.cumsum(f["traj_lengths"])
                for i, (start, end) in enumerate(zip(np.r_[0, ends[:-1]], ends)):
                    yield (
                        f"{path.name}:{i}",
                        f["states"][start:end],
                        f["actions"][start:end],
                    )


def action_roughness(action):
    # Gripper actions are deliberately discrete and do not enter this proxy.
    return float(np.square(np.diff(action[:, :6], axis=0)).mean())


class Demonstrations:
    def __init__(self, backend):
        self.tasks = tasks_for(backend)
        self.arrays = {key: [] for key in ("train", "quality", "validation")}
        self.details = {}
        seq = C["sequence"]
        for task_num, task in enumerate(self.tasks):
            demos = list(trajectories(task, backend))
            if len(demos) < 2:
                raise ValueError(f"Expected at least two demos for {task}")
            ids = np.random.default_rng(C["split_seed"] + task_num).permutation(
                len(demos)
            )
            n_val = max(1, round(len(ids) * C["validation_fraction"]))
            val = [demos[i] for i in sorted(ids[:n_val])]
            train = [demos[i] for i in sorted(ids[n_val:])]
            if any(
                len(x) != len(a)
                or a.shape != (len(x), 7)
                or len(x) < seq
                or not (np.isfinite(x).all() and np.isfinite(a).all())
                for _, x, a in demos
            ):
                raise ValueError(f"Invalid demonstration shapes or values for {task}")
            quality = sorted(train, key=lambda row: (action_roughness(row[2]), row[0]))
            quality = quality[
                : max(1, int(np.ceil(C["quality_keep_fraction"] * len(quality))))
            ]
            self.details[task] = {
                "train_ids": [row[0] for row in train],
                "quality_ids": [row[0] for row in quality],
                "validation_ids": [row[0] for row in val],
                "steps": {
                    name: sum(len(row[1]) for row in rows)
                    for name, rows in (("train", train), ("validation", val))
                },
                "files": {
                    str(p.relative_to(ROOT)): sha256(p) for p in datasets(task, backend)
                },
                "action_max_abs": max(float(abs(row[2]).max()) for row in demos),
            }
            for name, rows in (
                ("train", train),
                ("quality", quality),
                ("validation", val),
            ):
                obs = np.concatenate([row[1] for row in rows]).astype(np.float32)
                action = np.concatenate([row[2] for row in rows]).astype(np.float32)
                offsets = np.cumsum([0] + [len(row[1]) for row in rows])
                starts = np.concatenate(
                    [
                        np.arange(lo, hi - seq + 1)
                        for lo, hi in zip(offsets[:-1], offsets[1:])
                    ]
                )
                self.arrays[name].append((obs, action, starts))
                self.details[task][f"{name}_windows"] = len(starts)
            if backend == "robomimic":
                path = ROOT / "data" / task / "normalization.npz"
                self.details[task]["files"][str(path.relative_to(ROOT))] = sha256(path)
        combined = np.concatenate([data[0] for data in self.arrays["train"]])
        self.mean = combined.mean(axis=0)
        self.std = combined.std(axis=0).clip(min=0.001)
        self.details["normalizer"] = {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }
        self.fingerprint = digest(self.details)
        self.dim = len(self.mean)

    def batch(self, split, group, indices):
        obs, action, starts = self.arrays[split][group]
        rows = starts[indices, None] + np.arange(C["sequence"])[None, :]
        return (obs[rows] - self.mean) / self.std, action[rows]

    def windows(self, split, group):
        return len(self.arrays[split][group][2])


def configure_libero():
    from .common import UPSTREAMS
    import subprocess

    expected = UPSTREAMS["libero"]["revision"]
    rev = subprocess.check_output(
        ["git", "-C", str(LIBERO), "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != expected:
        raise RuntimeError(f"Expected official LIBERO {expected}, found {rev}")
    if os.environ.get("MUJOCO_GL") is None:
        os.environ["MUJOCO_GL"] = "disable" if sys.platform == "darwin" else "egl"
    sys.path.insert(0, str(LIBERO))
    sys.path.insert(0, str(CACHE / "dependencies"))
    config_dir = CACHE / "libero-config"
    config_dir.mkdir(exist_ok=True)
    root = LIBERO / "libero/libero"
    (config_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "benchmark_root": str(root),
                "bddl_files": str(root / "bddl_files"),
                "init_states": str(root / "init_files"),
                "assets": str(root / "assets"),
                "datasets": str(DATA.parent),
            }
        )
    )
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)


class LiberoEnv:
    def __init__(self, task):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs.env_wrapper import ControlEnv
        from robosuite.utils.transform_utils import quat2axisangle

        suite = benchmark.get_benchmark("libero_goal")()
        index = suite.get_task_names().index(task)
        spec = suite.get_task(index)
        bddl = (
            Path(get_libero_path("bddl_files")) / spec.problem_folder / spec.bddl_file
        )
        init = (
            Path(get_libero_path("init_states"))
            / spec.problem_folder
            / spec.init_states_file
        )
        self.states = torch.load(init, map_location="cpu", weights_only=False)
        self.fingerprints = {str(p.relative_to(ROOT)): sha256(p) for p in (init, bddl)}
        self.env = ControlEnv(
            bddl_file_name=str(bddl),
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            hard_reset=False,
            horizon=C["libero_horizon"] + 5,
        )
        self.limit = C["libero_horizon"]
        self.orientation = quat2axisangle

    def transform(self, obs):
        return np.concatenate(
            [
                obs["robot0_eef_pos"],
                self.orientation(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
                obs["robot0_joint_pos"],
            ]
        ).astype(np.float32)

    def reset(self, index):
        self.env.seed(300000 + index)
        self.env.reset()
        self.env.set_init_state(np.asarray(self.states[index]).copy())
        for _ in range(5):
            obs, _, _, _ = self.env.step(np.zeros(7))
        return self.transform(obs)

    def step(self, action):
        obs, _, done, _ = self.env.step(action)
        return self.transform(obs), bool(self.env.check_success()), bool(done)

    def close(self):
        self.env.close()


class RobomimicEnv:
    def __init__(self, task):
        from psr.envs.robomimic import RobotEnv

        self.env = RobotEnv(task)
        self.limit = self.env.limit
        self.fingerprints = {
            f"configs/{task}_env.json": sha256(ROOT / f"configs/{task}_env.json")
        }

    def reset(self, index):
        return self.env.reset(index)

    def step(self, action):
        obs, _, done, trunc, info = self.env.step(action)
        return obs, info["success"], done or trunc

    def close(self):
        self.env.close()


def reset_pools(backend):
    if backend == "libero_goal":
        pools = {key: C[f"libero_{key}_indices"] for key in ("anchor", "probe", "eval")}
    else:
        pools = {
            key: list(
                range(C[f"robomimic_{key}_base"], C[f"robomimic_{key}_base"] + 12)
            )
            for key in ("anchor", "probe", "eval")
        }
    unique = set().union(*[set(x) for x in pools.values()])
    if len(unique) != sum(map(len, pools.values())):
        raise ValueError(
            "Anchor, selector probe and public evaluation pools must be disjoint"
        )
    return pools


class Environments:
    def __init__(self, backend):
        if backend == "libero_goal":
            configure_libero()
        self.envs = []
        cls = LiberoEnv if backend == "libero_goal" else RobomimicEnv
        self.pools = reset_pools(backend)
        try:
            for task in tasks_for(backend):
                self.envs.append(cls(task))
            if backend == "libero_goal" and any(
                max(x) >= len(e.states) for x in self.pools.values() for e in self.envs
            ):
                raise ValueError("Reset index outside the official benchmark init bank")
        except BaseException:
            self.close()
            raise

    def close(self):
        for env in self.envs:
            env.close()
