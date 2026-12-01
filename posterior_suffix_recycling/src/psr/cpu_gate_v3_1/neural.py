"""Common T1 and T2 learner with a separately controlled A-family critic."""

import fcntl
from functools import lru_cache
from time import perf_counter

import torch

from psr.algorithms import fpo
from psr.cpu_gate.learn import atomic_save, data_hash
from psr.cpu_gate.tasks import Grid, contexts, target, task_hash
from psr.cpu_gate_v2.components import METHODS
from psr.cpu_gate_v3.neural import (
    CHAIN,
    Density,
    Problem as V3Problem,
    actor,
    eval_pool,
)
from psr.cpu_gate_v3.objectives import trust_step
from psr.models.flow import Critic
from psr.utils import model_hash

from .common import A1, A3, A_METHODS, C, CKPT, digest, rng, source


@lru_cache(maxsize=12)
def bc_checkpoint(seed):
    cfg = C["BC"]
    baseline_seed = seed + C["seed_offsets"]["bc"]
    generator = rng(baseline_seed)
    data = []
    for n in (cfg["train_rows"], cfg["validation_rows"]):
        obs = contexts(n, generator)
        actions = 0.5 * target(obs)[:, None] + 0.1 * torch.randn(
            n, 4, 2, generator=generator
        )
        data.extend((obs, actions))
    dataset = data_hash(data)
    key = digest([dataset, cfg, baseline_seed, source("T1")])
    path = CKPT / "bc" / f"{seed}-{key[:16]}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        return _load_or_fit_bc(path, key, dataset, baseline_seed, cfg, data)


def _load_or_fit_bc(path, key, dataset, baseline_seed, cfg, data):
    if path.exists():
        saved = torch.load(path, weights_only=False, map_location="cpu")
        if saved["fingerprint"] != key:
            raise ValueError("BC checkpoint fingerprint mismatch")
        return saved
    stamp = perf_counter()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(baseline_seed + 1)
        model = actor("T1")
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    order, noise = rng(baseline_seed + 2), rng(baseline_seed + 3)

    def loss(obs, actions, gen):
        t = torch.rand((len(obs), 1, 1), generator=gen)
        eps = torch.randn(actions.shape, generator=gen)
        return fpo.cfm(model, obs, actions, eps, t).mean()

    train_x, train_a, validation_x, validation_a = data
    for _ in range(cfg["updates"]):
        ix = torch.randint(len(train_x), (cfg["batch"],), generator=order)
        opt.zero_grad()
        loss(train_x[ix], train_a[ix], noise).backward()
        opt.step()
    with torch.no_grad():
        validation_loss = float(
            loss(validation_x, validation_a, rng(baseline_seed + 4))
        )
    result = dict(
        actor=model.state_dict(),
        dataset_sha256=dataset,
        BC_sha256=model_hash(model),
        BC_seed=baseline_seed,
        fingerprint=key,
        validation_loss=validation_loss,
        seconds=perf_counter() - stamp,
    )
    atomic_save(result, path)
    return result


def critic_fit(critic, optimizer, obs, returns, generator, protocol):
    cfg = C["critic"]
    if protocol == "original":
        batches = [torch.arange(len(obs))]
        coefficient = 1.0
    else:
        batches = (
            ix
            for _ in range(cfg["epochs"])
            for ix in torch.randperm(len(obs), generator=generator).split(
                cfg["minibatch"]
            )
            if len(ix) >= 2
        )
        coefficient = cfg["loss_coefficient"]
    count = 0
    for ix in batches:
        optimizer.zero_grad()
        (coefficient * (critic(obs[ix]) - returns[ix]).square().mean()).backward()
        torch.nn.utils.clip_grad_norm_(
            critic.parameters(), cfg["clip_norm"], error_if_nonfinite=True
        )
        optimizer.step()
        count += 1
    return count


class Problem(V3Problem):
    def __init__(self, config):
        if config.task not in ("T1", "T2"):
            raise ValueError(config.task)
        self.config = config
        bc = bc_checkpoint(config.seed) if config.task == "T1" else None
        self.bc_seconds = bc["seconds"] if bc else 0.0
        seed = config.seed + C["seed_offsets"]["train"]
        torch.manual_seed(seed)
        self.actor = actor(config.task)
        if bc:
            self.actor.load_state_dict(bc["actor"])
        self.critic = Critic(self.actor.obs_dim, hidden_dims=(64, 64))
        self.opt = torch.optim.Adam(self.actor.parameters(), lr=config.lr)
        self.value_opt = torch.optim.Adam(
            self.critic.parameters(), lr=C["critic"]["lr"]
        )
        self.random = {
            name: rng(seed + i)
            for i, name in enumerate(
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
        self.envs = (
            [Grid(seed * 31 + i) for i in range(16)] if config.task == "T2" else []
        )
        self.episodes = list(range(16))
        self.next_episode = 16
        self.progress = 0
        self.train_seconds = 0.0
        self.heads = None
        self.provenance = dict(
            dataset_sha256=bc["dataset_sha256"] if bc else None,
            BC_seed=bc["BC_seed"] if bc else None,
            BC_sha256=bc["BC_sha256"] if bc else None,
            BC_fingerprint=bc["fingerprint"] if bc else None,
            environment_sha256=task_hash(config.task),
            registered_training_rng_seed=seed,
            eval_pool=eval_pool(config.task, config.eval_seed),
            sampler="FPO ODE"
            if config.method == "fpo_adapted"
            else "strict H4 K2 L4 sigma=.05",
        )

    def update(self, remaining):
        used, stats = super().update(remaining)
        if self.config.method not in A_METHODS:
            stats["critic_steps"] = stats.get("optimizer_steps", 0)
        return used, stats

    def candidates(self, old, obs, trace, random):
        if self.config.method == A1:
            return trace[:, None], {}
        states, _, details = self.posterior(
            CHAIN, old, obs, trace, METHODS[self.config.backend], random
        )
        return states.detach(), details

    def trust(self, old, batch):
        stamp = perf_counter()
        obs, _, trace, advantage, returns, _, _ = batch
        states, stats = self.candidates(old, obs, trace, self.random)
        score = Density(self.actor)
        names, parameters = zip(*score.named_parameters())

        def density(theta):
            return torch.func.functional_call(
                score, dict(zip(names, theta)), (obs, states)
            )

        a = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
        stats["setup_and_posterior_seconds"] = perf_counter() - stamp
        stats.update(
            trust_step(
                parameters, density, a, self.config.radius, self.config.method == A3
            )
        )
        stamp = perf_counter()
        steps = critic_fit(
            self.critic,
            self.value_opt,
            obs,
            returns,
            self.random["optimization"],
            self.config.critic_protocol,
        )
        stats.update(
            critic_seconds=perf_counter() - stamp, actor_steps=1, critic_steps=steps
        )
        return stats
