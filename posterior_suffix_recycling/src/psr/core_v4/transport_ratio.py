"""Frozen-prefix transport in fixed-diagonal Gaussian path policies."""

import copy
from time import perf_counter

import numpy as np
import torch

from psr.cpu_gate.learn import update as ppo_update
from psr.cpu_gate.tasks import Grid, T1_reward, task_hash
from psr.cpu_gate_v2.components import METHODS
from psr.cpu_gate_v3.neural import CHAIN, SETTINGS, collect, draw, evaluate, eval_pool
from psr.cpu_gate_v3.p1 import (
    Actor as LinearActor,
    CHAIN as LINEAR_CHAIN,
    Laws,
    features,
    targets,
)
from psr.cpu_gate_v3.objectives import ppo_gate
from psr.cpu_gate_v3_1.neural import Problem as PriorProblem
from psr.models.flow import Actor, Critic
from psr.samplers.strict import normal_logp, ppo_loss
from psr.utils import model_hash

from .common import C, digest, rng

TERMINAL = "terminal_only_exact"
CFG = C["R1"]


@torch.no_grad()
def old_means(chain, old, obs, trace):
    return torch.stack(
        [chain.mean(old, trace[:, i], obs, i) for i in range(chain.L)], dim=1
    )


def transport(chain, new, obs, path, cached_old_mean, alpha, *, detach_path_grad=False):
    """Unit-Jacobian triangular map. Final suffix is a placeholder in the density."""
    if alpha not in (0, 0.5, 1):
        raise ValueError("Only the three frozen transport strengths are supported")
    obs, path, means = obs.detach(), path.detach(), cached_old_mean.detach()
    if chain.K == path.shape[2] or alpha == 0:
        old_lp = torch.zeros(len(obs), dtype=torch.float64)
        for i in range(chain.L):
            k = chain.K if i == chain.L - 1 else path.shape[2]
            old_lp += normal_logp(path[:, i + 1, :k], means[:, i, :k], chain.sigma).sum(
                (-1, -2)
            )
        return path, chain.log_density(new, obs, path) - old_lp - normal_logp(
            path[:, 0], 0, 1
        ).sum((-1, -2))
    previous = path[:, 0]
    mapped = [previous]
    ratio = torch.zeros(len(obs), dtype=torch.float64, device=obs.device)
    for i in range(chain.L):
        mu = chain.mean(new, previous, obs, i)
        next_v = path[:, i + 1, chain.K :] + alpha * (
            mu[:, chain.K :] - means[:, i, chain.K :]
        )
        current = torch.cat(
            (
                path[:, i + 1, : chain.K],
                next_v.detach() if detach_path_grad else next_v,
            ),
            dim=1,
        )
        rprefix = normal_logp(
            current[:, : chain.K], mu[:, : chain.K], chain.sigma
        ) - normal_logp(path[:, i + 1, : chain.K], means[:, i, : chain.K], chain.sigma)
        ratio = ratio + rprefix.sum((-1, -2))
        if alpha != 1 and i < chain.L - 1:
            rsuffix = normal_logp(
                current[:, chain.K :], mu[:, chain.K :], chain.sigma
            ) - normal_logp(
                path[:, i + 1, chain.K :], means[:, i, chain.K :], chain.sigma
            )
            ratio = ratio + rsuffix.sum((-1, -2))
        mapped.append(current)
        previous = current
    return torch.stack(mapped, dim=1), ratio


def inverse(chain, new, old, obs, mapped, alpha):
    old_path = [mapped[:, 0]]
    for i in range(chain.L):
        mu_new = chain.mean(new, mapped[:, i], obs, i)
        mu_old = chain.mean(old, old_path[i], obs, i)
        suffix = mapped[:, i + 1, chain.K :] - alpha * (
            mu_new[:, chain.K :] - mu_old[:, chain.K :]
        )
        old_path.append(torch.cat((mapped[:, i + 1, : chain.K], suffix), dim=1))
    return torch.stack(old_path, dim=1)


class CoupledActor(Actor):
    def __init__(self, strength):
        super().__init__(4, H=4, action_dim=2, hidden_dims=(48, 48))
        self.strength = strength

    def forward(self, z, t, obs):
        output = super().forward(z, t, obs)
        prefix = output[:, :2] + self.strength * z[:, 2:].tanh()
        return torch.cat((prefix, output[:, 2:]), dim=1)


def bandit_target(scene, obs):
    x, y, z, w = obs.unbind(1)
    if scene == "heldout_coupling":
        return (
            torch.stack(((2.2 * x + y * z).sin(), (1.5 * z - x * w).tanh()), dim=1)
            * 0.75
        )
    return torch.stack(((x + 0.7 * y).tanh(), (z - w).sin()), dim=1) * 0.75


def reward(scene, obs, actions):
    if scene == "T1":
        return T1_reward(obs, actions)
    return (
        -(actions[:, :2].clamp(-1, 1) - bandit_target(scene, obs)[:, None])
        .square()
        .mean((1, 2))
    )


class Learner(PriorProblem):
    def __init__(self, spec):
        from psr.cpu_gate_v3_1.common import Trial

        self.spec = spec
        self.scene = spec.scene
        self.mode = spec.method
        seed = spec.train_seed
        actual_method = self.mode if self.mode not in CFG["alpha"] else TERMINAL
        task = "T2" if spec.scene == "T2" else "T1"
        self.config = Trial(
            spec.phase,
            task,
            actual_method,
            seed,
            spec.eval_seed,
            spec.budget,
            lr=CFG["lr"],
            radius=0.02,
            backend="shared_rank8",
            seconds=spec.seconds,
            schedule="linear" if actual_method == "fpo_adapted" else "constant",
        )
        torch.manual_seed(seed)
        strength = 0.7 if spec.scene == "weak_coupling" else 3.0
        self.actor = (
            Actor(2 if task == "T2" else 4, H=4, action_dim=2, hidden_dims=(64, 64))
            if spec.scene in ("T1", "T2")
            else CoupledActor(strength)
        )
        self.critic = Critic(self.actor.obs_dim, hidden_dims=(64, 64))
        self.opt = torch.optim.Adam(self.actor.parameters(), lr=CFG["lr"])
        self.value_opt = torch.optim.Adam(self.critic.parameters(), lr=CFG["critic_lr"])
        self.random = {
            key: rng(seed + i)
            for i, key in enumerate(
                (
                    "environment",
                    "rollout",
                    "optimization",
                    "posterior",
                    "calibration",
                    "fold",
                ),
                1,
            )
        }
        self.envs = [Grid(seed * 31 + i) for i in range(16)] if task == "T2" else []
        self.episodes = list(range(16))
        self.next_episode = 16
        self.progress = 0
        self.train_seconds = 0.0
        self.heads = None
        self.initialization = {
            "actor": model_hash(self.actor),
            "critic": model_hash(self.critic),
            "dataset": None,
            "eval_pool": eval_pool(task, spec.eval_seed),
            "environment": task_hash(task),
            "scene": spec.scene,
        }

    def observe(self):
        if self.scene in ("T1", "T2"):
            return evaluate(self.actor, self.config, False)
        with torch.no_grad():
            obs = torch.rand(1024, 4, generator=rng(self.spec.eval_seed)) * 2 - 1
            raw, _ = draw(
                self.actor, self.config.method, obs, rng(self.spec.eval_seed + 123)
            )
            return {"return": float(reward(self.scene, obs, raw).mean())}

    def update(self, limit):
        # Retain the unmodified v3.1 learning controls on its original environments.
        if self.scene in ("T1", "T2") and self.mode not in CFG["alpha"]:
            used, stats = super().update(limit)
            return used, {k: v for k, v in stats.items() if isinstance(v, (int, float))}
        start = perf_counter()
        old = copy.deepcopy(self.actor).eval().requires_grad_(False)
        if self.scene in ("T1", "T2"):
            batch, _ = collect(self, old, limit)
        else:
            with torch.no_grad():
                n = min(128, limit)
                obs = torch.rand(n, 4, generator=self.random["environment"]) * 2 - 1
                raw, trace = draw(old, self.config.method, obs, self.random["rollout"])
                ret = reward(self.scene, obs, raw)
                batch = (obs, raw, trace, ret - self.critic(obs), ret, n, n)
        obs, _, trace, raw_adv, returns, used, _ = batch
        if self.mode not in CFG["alpha"]:
            if self.mode == "fpo_adapted":
                frac = (
                    self.train_seconds / self.spec.seconds
                    if self.spec.seconds
                    else (self.progress + used - 1) / self.spec.budget
                )
                rate = CFG["lr"] * max(0.0, 1 - frac)
                self.opt.param_groups[0]["lr"] = rate
                self.value_opt.param_groups[0]["lr"] = rate
            kernel = METHODS.get(self.config.method)
            stats = ppo_update(
                self.actor,
                self.critic,
                self.opt,
                self.value_opt,
                old,
                batch,
                CHAIN,
                self.config.method,
                kernel,
                self.random,
                f"core-{self.progress}",
                self.spec.key,
                settings=SETTINGS,
            )
            self.progress += used
            return used, {k: v for k, v in stats.items() if isinstance(v, (int, float))}
        a = (raw_adv - raw_adv.mean()) / (raw_adv.std(unbiased=False) + 1e-8)
        means = old_means(CHAIN, old, obs, trace)
        alpha = CFG["alpha"][self.mode]
        stats = {
            "sampling_and_old_means_seconds": perf_counter() - start,
            "ratio_seconds": 0.0,
            "transport_backward_seconds": 0.0,
            "ratio_variance": 0.0,
            "clipping_fraction": 0.0,
            "gradient_norm": 0.0,
            "optimizer_steps": 0,
        }
        for _ in range(CFG["epochs"]):
            for ix in torch.randperm(
                len(obs), generator=self.random["optimization"]
            ).split(CFG["batch"]):
                if len(ix) < 2:
                    continue
                stamp = perf_counter()
                _, lr = transport(
                    CHAIN, self.actor, obs[ix], trace[ix], means[ix], alpha
                )
                loss = (
                    ppo_loss(lr, a[ix])
                    + 0.5 * (self.critic(obs[ix]) - returns[ix]).square().mean()
                )
                stats["ratio_seconds"] += perf_counter() - stamp
                stamp = perf_counter()
                self.opt.zero_grad(set_to_none=True)
                self.value_opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), 1.0, error_if_nonfinite=True
                )
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), 1.0, error_if_nonfinite=True
                )
                self.opt.step()
                self.value_opt.step()
                stats["transport_backward_seconds"] += perf_counter() - stamp
                stats["ratio_variance"] += float(lr.detach().exp().var(unbiased=False))
                stats["clipping_fraction"] += float(
                    (~ppo_gate(lr.detach().exp(), a[ix])).float().mean()
                )
                stats["gradient_norm"] += float(gn)
                stats["optimizer_steps"] += 1
        self.progress += used
        return used, stats

    def snapshot(self):
        return copy.deepcopy(self.state_dict())

    def restore(self, state):
        self.load_state_dict(state)


def toy_learning(seed, method, steps=48):
    """Analytic U and Y oracle learners on the independent six-parameter task."""
    torch.manual_seed(seed)
    learner = LinearActor()
    laws = Laws()
    opt = torch.optim.Adam(learner.parameters(), lr=0.009)
    obs_rng, trace_rng = rng(seed + 10), rng(seed + 11)
    curve = []
    law = laws.laws.get(method.removeprefix("exact_"))
    ref_obs = torch.rand(1024, 2, generator=rng(820011), dtype=torch.float64) * 2 - 1
    y_law = laws.laws["Y"]
    for i in range(steps + 1):
        if i % 6 == 0:
            with torch.no_grad():
                mu = features(ref_obs) @ learner.weight @ laws.drift[y_law.index].T
                score = (
                    -(mu - targets(ref_obs)).square().sum(1).mean()
                    - laws.cov[y_law.index][:, y_law.index].trace()
                )
                curve.append({"interactions": 128 * i, "return": float(score)})
        if i == steps:
            break
        old = copy.deepcopy(learner).requires_grad_(False)
        x = torch.rand(128, 2, generator=obs_rng, dtype=torch.float64) * 2 - 1
        trace, _ = LINEAR_CHAIN.sample(old, x, trace_rng)
        r = -(trace[:, -1, 0] - targets(x)).square().sum(1)
        adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-8)
        cache = old_means(LINEAR_CHAIN, old, x, trace)
        if law:
            value = law.whiten(trace.flatten(1))
        for _ in range(2):
            if law:
                ratio = law.score(value, features(x), learner.weight) - law.score(
                    value, features(x), old.weight
                )
            else:
                _, ratio = transport(
                    LINEAR_CHAIN, learner, x, trace, cache, CFG["alpha"][method]
                )
            opt.zero_grad()
            ppo_loss(ratio, adv).backward()
            opt.step()
    return {
        "method": method,
        "seed": seed,
        "curve": curve,
        "auc": float(np.trapz([r["return"] for r in curve], dx=6) / steps),
        "final_return": curve[-1]["return"],
        "evaluation_pool": digest(ref_obs.tolist()),
    }
