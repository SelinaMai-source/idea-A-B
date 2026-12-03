"""Closed-loop calibration on causal pre-action observations from LIBERO states."""

from dataclasses import dataclass
from time import monotonic
from xml.etree import ElementTree

import h5py
import numpy as np
import torch

from psr.core_v5.bc import RolloutTimeout, Trainer, cpu_copy
from psr.core_v5.common import C as V5, digest
from psr.core_v5.robot import DATA, LIBERO, Environments, datasets
from psr.utils import ROOT, sha256

from .common import C, check_time

MODES = ("continuous_proprio", "rolling_proprio", "rolling_privileged")
JOINTS = ("akita_black_bowl_1_joint0", "plate_1_joint0")
TASKS = V5["libero_tasks"]


def input_paths():
    root = LIBERO / "libero/libero"
    return [DATA / f"{t}_demo.hdf5" for t in TASKS] + [
        p
        for task in TASKS
        for folder in ("init_files", "bddl_files")
        for p in (root / folder / "libero_goal").glob(f"{task}.*")
    ]


def joint_ranges(env):
    return [
        tuple(map(int, env.env.sim.model.get_joint_qpos_addr(name))) for name in JOINTS
    ]


def scene_from_qpos(qpos, ranges):
    return np.concatenate([qpos[start:stop] for start, stop in ranges]).astype(
        np.float32
    )


def extract_demos(bank, deadline):
    start = monotonic()
    result, correspondence = [], {}
    for task, env in zip(TASKS, bank.envs):
        ranges = joint_ranges(env)
        model = env.env.sim.model
        (path,) = datasets(task, "libero_goal")
        rows, follow_errors, same_errors = [], [], []
        with h5py.File(path) as file:
            demos = file["data"]
            for name in sorted(demos, key=lambda key: int(key.split("_")[1])):
                check_time(deadline)
                d = demos[name]
                states = d["states"][()]
                action = d["actions"][()].astype(np.float32)
                state_mask = []
                for flat in states:
                    raw = env.env.regenerate_obs_from_state(flat.copy())
                    proprio = env.transform(raw)
                    objects = scene_from_qpos(flat[1 : 1 + model.nq], ranges)
                    np.testing.assert_allclose(
                        env.env.sim.data.qpos[: model.nq],
                        flat[1 : 1 + model.nq],
                        atol=1e-11,
                        rtol=0,
                    )
                    state_mask.append(np.r_[proprio, objects])
                obs = np.asarray(state_mask, dtype=np.float32)
                archive = d["obs/joint_states"][()]
                indices = slice(8, 15)
                follow_errors.extend(
                    np.abs(obs[1:, indices] - archive[:-1]).mean(axis=1)
                )
                same_errors.extend(np.abs(obs[:, indices] - archive).mean(axis=1))
                if len(obs) != len(action) or not (
                    np.isfinite(obs).all() and np.isfinite(action).all()
                ):
                    raise ValueError(f"Corrupt demonstration {task}/{name}")
                rows.append((name, obs, action))
        result.append(rows)
        correspondence[task] = {
            "follow_state_joint_mae": float(np.mean(follow_errors)),
            "same_index_joint_mae": float(np.mean(same_errors)),
            "free_joint_qpos_ranges": ranges,
            "training_time_alignment": "states[t] before actions[t]",
        }
    return result, {
        "seconds": monotonic() - start,
        "archive_obs_alignment": correspondence,
    }


class DemoData:
    def __init__(self, trajectories, mode):
        self.tasks = TASKS
        self.mode = mode
        self.dim = 29 if mode == "rolling_privileged" else 15
        self.arrays = {name: [] for name in ("train", "validation")}
        self.details = {"mode": mode}
        length = V5["sequence"]
        for g, demos in enumerate(trajectories):
            indices = np.random.default_rng(V5["split_seed"] + g).permutation(
                len(demos)
            )
            n = round(len(demos) * V5["validation_fraction"])
            for name, subset in (("train", indices[n:]), ("validation", indices[:n])):
                rows = [demos[i] for i in sorted(subset)]
                obs = np.concatenate([obs[:, : self.dim] for _, obs, _ in rows])
                act = np.concatenate([act for _, _, act in rows])
                offsets = np.cumsum([0, *[len(obs) for _, obs, _ in rows]])
                # Rolling uses one causal history at each anchor, including
                # the padded initial times. The continuous learner supervises
                # each position of each sampled full 16-step sequence.
                starts_at = length - 1 if mode == "continuous_proprio" else 0
                ends = np.concatenate(
                    [
                        np.arange(lo + starts_at, hi)
                        for lo, hi in zip(offsets[:-1], offsets[1:])
                    ]
                )
                starts = np.repeat(offsets[:-1], np.diff(offsets) - starts_at)
                self.arrays[name].append((obs, act, ends, starts))
                self.details.setdefault(TASKS[g], {})[name] = [
                    demo_id for demo_id, _, _ in rows
                ]
        all_train = np.concatenate([d[0] for d in self.arrays["train"]])
        self.mean = all_train.mean(axis=0)
        self.std = all_train.std(axis=0).clip(min=0.001)
        self.details["normalizer"] = {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }
        self.fingerprint = digest(self.details)

    def windows(self, split, group):
        return len(self.arrays[split][group][2])

    def batch(self, split, group, indices):
        obs, actions, ends, starts = self.arrays[split][group]
        rows = ends[indices, None] + np.arange(1 - V5["sequence"], 1)[None, :]
        rows = np.maximum(rows, starts[indices, None])
        return (obs[rows] - self.mean) / self.std, actions[rows]


class Learner(Trainer):
    def __init__(self, data, seed, device):
        super().__init__(data, seed, device)
        self.ema = None

    def loss(self, group, x, action):
        pred, _ = self.policy(self.tensor(x), self.tensor(group))
        diff = pred - self.tensor(action)
        if self.data.mode != "continuous_proprio":
            diff = diff[:, -1:]
        return diff.square().mean(dim=(1, 2))

    @torch.no_grad()
    def enable_ema(self):
        self.ema = [p.detach().clone() for p in self.policy.parameters()]

    def update(self, *args, **kwargs):
        value = super().update(*args, **kwargs)
        if self.ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(
                    self.ema, list(self.policy.parameters()), 1 - C["ema_decay"]
                )
        return value

    def snapshot(self):
        state = super().snapshot()
        state["ema"] = cpu_copy(self.ema)
        return state

    def restore(self, state, restore_global=False):
        super().restore(state, restore_global)
        self.ema = (
            [p.to(self.device).clone() for p in state["ema"]]
            if state.get("ema") is not None
            else None
        )

    def enable_ema_eval(self):
        if self.ema is not None:
            with torch.no_grad():
                torch._foreach_copy_(list(self.policy.parameters()), self.ema)


def clone(data, state, device):
    with torch.random.fork_rng(devices=[]):
        model = Learner(data, state["seed"], device)
    model.restore(state)
    return model


def checked_banks():
    bank = Environments("libero_goal")
    groups = [
        set(C[key])
        for key in (
            "calibration_resets",
            "comparison_resets_after_calibration",
            "selector_resets",
        )
    ]
    held = set(V5["libero_eval_indices"])
    if len(set.union(*groups, held)) != sum(map(len, [*groups, held])):
        bank.close()
        raise ValueError("R0 calibration and probe indices must exclude the final bank")
    return bank


@dataclass
class Pool:
    envs: list
    indices: list
    kind: str

    @torch.inference_mode()
    def rollout(self, learner, indices=None, deadline=None):
        indices = self.indices if indices is None else indices
        if not set(indices) <= set(self.indices):
            raise ValueError(f"No access to requested reset from {self.kind}")
        rows = []
        try:
            for g, env in enumerate(self.envs):
                group = learner.tensor(np.array([g]))
                ranges = joint_ranges(env)
                for index in indices:
                    started = monotonic()
                    if deadline is not None:
                        check_time(deadline)
                    obs = env.reset(index)
                    reset_s = monotonic() - started
                    bowl_start = env.env.sim.data.qpos[
                        ranges[0][0] : ranges[0][0] + 3
                    ].copy()
                    nearest, lift, hidden, history = float("inf"), 0.0, None, []
                    for step in range(env.limit):
                        if deadline is not None:
                            check_time(deadline)
                        q = env.env.sim.data.qpos
                        bowl = q[ranges[0][0] : ranges[0][0] + 3]
                        nearest = min(nearest, float(np.linalg.norm(obs[:3] - bowl)))
                        lift = max(lift, float(bowl[2] - bowl_start[2]))
                        vector = (
                            np.r_[obs, scene_from_qpos(q, ranges)]
                            if learner.data.dim == 29
                            else obs
                        )
                        vector = (vector - learner.data.mean) / learner.data.std
                        if learner.data.mode == "continuous_proprio":
                            x = vector[None, None, :]
                        else:
                            if len(history) == V5["sequence"]:
                                history.pop(0)
                            history.append(vector)
                            pad = [history[0]] * (V5["sequence"] - len(history))
                            x = np.asarray(pad + history, dtype=np.float32)[None, :, :]
                            hidden = None
                        action, hidden = learner.policy(
                            learner.tensor(x), group, hidden
                        )
                        obs, success, stop = env.step(action[0, -1].cpu().numpy())
                        if success or stop:
                            break
                    lift = max(
                        lift,
                        float(env.env.sim.data.qpos[ranges[0][0] + 2] - bowl_start[2]),
                    )
                    phase = (
                        "success"
                        if success
                        else "lifted"
                        if lift >= 0.04
                        else "approached"
                        if nearest <= 0.08
                        else "no_approach"
                    )
                    rows.append(
                        {
                            "task": TASKS[g],
                            "reset_id": index,
                            "success": int(success),
                            "steps": step + 1,
                            "seconds": monotonic() - started,
                            "reset_seconds": reset_s,
                            "approx_stage": phase,
                            "nearest_bowl_m": nearest,
                            "max_lift_m": lift,
                        }
                    )
        except TimeoutError as exc:
            raise RolloutTimeout(rows) from exc
        return rows


def replay_demos(deadline):
    from libero.libero.utils.utils import postprocess_model_xml

    bank = Environments("libero_goal")
    rows = []
    try:
        for task, env in zip(TASKS, bank.envs):
            (path,) = datasets(task, "libero_goal")
            with h5py.File(path) as f:
                for name in ("demo_0", "demo_12"):
                    check_time(deadline)
                    d = f["data"][name]
                    states, actions = d["states"][()], d["actions"][()]
                    tree = ElementTree.fromstring(
                        postprocess_model_xml(d.attrs["model_file"], {})
                    )
                    for entry in tree.findall(".//asset/*"):
                        resource = entry.get("file", "")
                        if "/chiliocosm/assets/" in resource:
                            local = (
                                LIBERO
                                / "libero/libero/assets"
                                / resource.split("/chiliocosm/assets/", 1)[1]
                            )
                            if not local.is_file():
                                raise FileNotFoundError(local)
                            entry.set("file", str(local))
                    model_xml = ElementTree.tostring(tree, encoding="unicode")
                    env.env.reset_from_xml_string(model_xml)
                    env.env.sim.reset()
                    obs = env.env.regenerate_obs_from_state(states[0].copy())
                    starting_joint_error = float(
                        abs(obs["robot0_joint_pos"] - states[0, 1:8]).max()
                    )
                    post_action_joint_mae, hit = [], False
                    for step, action in enumerate(actions):
                        check_time(deadline)
                        obs, success, _ = env.step(action)
                        hit = hit or success
                        if step + 1 < len(states):
                            post_action_joint_mae.append(
                                float(abs(obs[8:15] - states[step + 1, 1:8]).mean())
                            )
                    rows.append(
                        {
                            "task": task,
                            "demo": name,
                            "recorded_actions": len(actions),
                            "simulator_success": hit,
                            "archive_final_done": int(d["dones"][-1]),
                            "start_joint_max_error": starting_joint_error,
                            "joint_mae_vs_next_raw_state": float(
                                np.mean(post_action_joint_mae)
                            ),
                        }
                    )
    finally:
        bank.close()
    return rows


def data_hashes(bank):
    return {str(p.relative_to(ROOT)): sha256(p) for p in input_paths()} | {
        k: v for env in bank.envs for k, v in env.fingerprints.items()
    }
