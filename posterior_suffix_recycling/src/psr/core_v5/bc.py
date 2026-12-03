"""Shared task-conditioned recurrent BC and complete optimizer state."""

import copy
import random
from dataclasses import dataclass
from time import monotonic

import numpy as np
import torch
from torch import nn

from .common import C


class Policy(nn.Module):
    def __init__(self, features, tasks):
        super().__init__()
        self.rnn = nn.GRU(features + tasks, C["hidden"], batch_first=True)
        self.head = nn.Linear(C["hidden"], 7)
        self.tasks = tasks

    def forward(self, observation, group, hidden=None):
        task = nn.functional.one_hot(group, self.tasks).to(observation.dtype)
        task = task[:, None, :].expand(-1, observation.size(1), -1)
        x, hidden = self.rnn(torch.cat((observation, task), dim=-1), hidden)
        return self.head(x).tanh(), hidden


def install_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(C["torch_threads"])


def fixed_lr(step):
    return 1.0


class Trainer:
    def __init__(self, data, seed, device):
        self.data = data
        self.device = torch.device(device)
        self.seed = seed
        self.ngroups = len(data.tasks)
        self.policy = Policy(data.dim, self.ngroups).to(self.device)
        self.policy.rnn.flatten_parameters()
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=C["learning_rate"], foreach=False
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, fixed_lr)
        self.steps = 0
        self.order = []
        self.mix = np.random.default_rng(np.random.SeedSequence([seed, 7381]))
        self.rngs = [
            np.random.default_rng(np.random.SeedSequence([seed, 3209, i]))
            for i in range(self.ngroups)
        ]

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device)

    def loss(self, group, x, action):
        predicted, _ = self.policy(self.tensor(x), self.tensor(group))
        return (predicted - self.tensor(action)).square().mean(dim=(1, 2))

    def update(self, mixture, split="train", *, weighted=False, log_order=True):
        mixture = np.asarray(mixture, dtype=float)
        if (
            mixture.shape != (self.ngroups,)
            or (mixture < 0).any()
            or not np.isclose(mixture.sum(), 1)
        ):
            raise ValueError("Expected a normalized nonnegative task mixture")
        batch = C["batch"]
        if weighted:
            groups = np.repeat(np.arange(self.ngroups), batch // self.ngroups)
            per_sample = mixture[groups] / (batch // self.ngroups)
        else:
            groups = np.searchsorted(mixture.cumsum(), self.mix.random(batch)).clip(
                max=self.ngroups - 1
            )
        rows = np.empty(len(groups), dtype=np.int32)
        observations, actions = [], []
        order = np.argsort(groups, kind="stable")
        sorted_groups = groups[order]
        for g in range(self.ngroups):
            mask = sorted_groups == g
            if not mask.any():
                continue
            ix = self.rngs[g].integers(
                self.data.windows(split, g), size=int(mask.sum())
            )
            rows[order[mask]] = ix
            x, a = self.data.batch(split, g, ix)
            observations.append(x)
            actions.append(a)
        losses = self.loss(
            sorted_groups, np.concatenate(observations), np.concatenate(actions)
        )
        loss = (
            (losses * self.tensor(per_sample[order].astype(np.float32))).sum()
            if weighted
            else losses.mean()
        )
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        self.steps += 1
        if log_order:
            self.order.append((split, groups.astype(np.int8), rows))
        return float(loss.detach().cpu())

    @torch.inference_mode()
    def validation(self):
        values = []
        for g in range(self.ngroups):
            n = self.data.windows("validation", g)
            idx = np.linspace(
                0, n - 1, min(C["validation_windows_per_group"], n), dtype=int
            )
            x, a = self.data.batch("validation", g, idx)
            values.append(float(self.loss(np.full(len(idx), g), x, a).mean().cpu()))
        return np.asarray(values)

    def snapshot(self):
        self.synchronize()
        return {
            "policy": {
                key: value.detach().cpu().clone()
                for key, value in self.policy.state_dict().items()
            },
            "optimizer": cpu_copy(self.optimizer.state_dict()),
            "scheduler": copy.deepcopy(self.scheduler.state_dict()),
            "mix_rng": copy.deepcopy(self.mix.bit_generator.state),
            "group_rngs": [copy.deepcopy(r.bit_generator.state) for r in self.rngs],
            "steps": self.steps,
            "data_order": list(self.order),
            "seed": self.seed,
            "data_fingerprint": self.data.fingerprint,
            "global_rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(self.device)
                if self.device.type == "cuda"
                else None,
            },
        }

    def restore(self, state, restore_global=False):
        if (
            state["data_fingerprint"] != self.data.fingerprint
            or state["seed"] != self.seed
        ):
            raise ValueError("Checkpoint demo split or seed mismatch")
        self.policy.load_state_dict(state["policy"])
        self.optimizer.load_state_dict(cpu_copy(state["optimizer"]))
        self.scheduler.load_state_dict(state["scheduler"])
        self.mix.bit_generator.state = state["mix_rng"]
        for rng, source in zip(self.rngs, state["group_rngs"]):
            rng.bit_generator.state = source
        self.steps = state["steps"]
        self.order = list(state["data_order"])
        if restore_global:
            rng = state["global_rng"]
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            if self.device.type == "cuda" and rng["cuda"] is not None:
                torch.cuda.set_rng_state(rng["cuda"], self.device)


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(v) for key, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    return copy.deepcopy(value)


def clone_trainer(data, state, device):
    # Module construction advances CPU torch RNG. A discarded branch cannot
    # change the randomness of the subsequently executed main update.
    with torch.random.fork_rng(devices=[]):
        clone = Trainer(data, state["seed"], device)
    clone.restore(state)
    return clone


@dataclass
class EnvironmentPool:
    envs: list
    indices: list
    kind: str

    def rollout(self, trainer, indices=None, deadline=None):
        ids = self.indices if indices is None else indices
        if not set(ids).issubset(self.indices):
            raise ValueError(f"Indices outside {self.kind} pool")
        return rollout(trainer, self.envs, ids, deadline)


class RolloutTimeout(TimeoutError):
    def __init__(self, rows):
        super().__init__("Rollout deadline reached")
        self.completed = rows


@torch.inference_mode()
def rollout(trainer, envs, indices, deadline=None):
    rows = []
    for g, env in enumerate(envs):
        task = trainer.data.tasks[g]
        group = trainer.tensor(np.array([g]))
        for reset_id in indices:
            started = monotonic()
            if deadline is not None and started >= deadline:
                raise RolloutTimeout(rows)
            obs = env.reset(reset_id)
            reset_seconds = monotonic() - started
            hidden = None
            for i in range(env.limit):
                if deadline is not None and monotonic() >= deadline:
                    raise RolloutTimeout(rows)
                normalized = (obs - trainer.data.mean) / trainer.data.std
                action, hidden = trainer.policy(
                    trainer.tensor(normalized[None, None, :]), group, hidden
                )
                obs, success, done = env.step(action[0, 0].cpu().numpy())
                if success or done:
                    break
            rows.append(
                {
                    "task": task,
                    "reset_id": reset_id,
                    "success": int(success),
                    "steps": i + 1,
                    "seconds": monotonic() - started,
                    "reset_seconds": reset_seconds,
                }
            )
    return rows
