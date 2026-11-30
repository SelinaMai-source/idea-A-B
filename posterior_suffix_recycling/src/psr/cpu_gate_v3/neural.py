"""T1/T2 and Gymnasium Pendulum-v1 CPU adapters."""

import copy
from functools import lru_cache
import inspect
import math
from time import perf_counter

from gymnasium.envs.classic_control.pendulum import PendulumEnv
import numpy as np
import torch

from psr.algorithms import dppo, fpo, reinflow
from psr.cpu_gate.common import TERMINAL
from psr.cpu_gate.learn import atomic_save, data_hash, update as old_update
from psr.cpu_gate.posterior import Kernel, guide_logpdf, physical
from psr.cpu_gate.tasks import (
    Grid,
    T1_reward,
    contexts,
    grid_transitions,
    target,
    task_hash,
)
from psr.cpu_gate_v2.components import METHODS, mean_vjp, propose, shared_shape
from psr.envs.chunk import execute_chunk
from psr.evaluation.robot import generate
from psr.models.flow import Actor, Critic
from psr.samplers.strict import Chain, candidate_log_density
from psr.utils import ROOT, sha256

from . import baselines
from .common import C, CKPT, digest, rng
from .objectives import CrossFittedGate, gate_loss, trust_step

CHAIN = Chain(L=4, K=2, sigma=0.05)
TASKS = ("T1", "T2", "Pendulum-v1")
SETTINGS = {"epochs": C["epochs"], "minibatch": C["minibatch"], "clip": C["clip"]}
PAPERS = (
    "dppo_adapted",
    "reinflow_adapted",
    "fpo_adapted",
    "policyflow_adapted",
    "flowdppo_adapted",
)


def actor(task):
    return Actor(
        {"T1": 4, "T2": 2, "Pendulum-v1": 3}[task],
        H=4,
        action_dim=1 if task == "Pendulum-v1" else 2,
        hidden_dims=(64, 64),
    )


@lru_cache(maxsize=24)
def bc_data(seed):
    g = rng(seed + C["bc_seed_offset"])
    arrays = []
    for n in (4096, 1024):
        obs = contexts(n, g)
        action = 0.5 * target(obs)[:, None] + 0.1 * torch.randn((n, 4, 2), generator=g)
        arrays.extend((obs, action))
    return (*arrays, data_hash(arrays))


def bc_checkpoint(seed, family):
    data, actions, val, val_a, ds = bc_data(seed)
    bc_settings = digest(
        [
            ds,
            seed,
            family,
            C["bc_steps"],
            C["bc_batch"],
            C["bc_lr"],
            sha256(__file__),
            sha256(ROOT / "src/psr/models/flow.py"),
            sha256(
                ROOT
                / f"src/psr/algorithms/{'dppo' if family=='diffusion' else 'fpo'}.py"
            ),
        ]
    )
    path = CKPT / "bc" / f"{seed}-{family}-{bc_settings[:12]}.pt"
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["training_key"] != bc_settings:
            raise ValueError(f"BC fingerprint mismatch {path.name}")
        return path, state
    tick = perf_counter()
    seed_bc = seed + C["bc_seed_offset"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed_bc + 1)
        net = actor("T1")
    training_model = dppo.DPPO(net) if family == "diffusion" else None
    opt = torch.optim.Adam(net.parameters(), lr=C["bc_lr"])
    order, noise = rng(seed_bc + 2), rng(seed_bc + 3)

    def loss(obs, action, g):
        if training_model is not None:
            return training_model.bc(obs, action, g)
        t = torch.rand((len(obs), 1, 1), generator=g)
        eps = torch.randn(action.shape, generator=g)
        return fpo.cfm(net, obs, action, eps, t).mean()

    for _ in range(C["bc_steps"]):
        index = torch.randint(len(data), (C["bc_batch"],), generator=order)
        opt.zero_grad()
        loss(data[index], actions[index], noise).backward()
        opt.step()
    with torch.no_grad():
        validation = float(loss(val, val_a, rng(seed_bc + 4)))
    state = dict(
        actor=net.state_dict(),
        data_sha256=ds,
        training_key=bc_settings,
        wall_seconds=perf_counter() - tick,
        validation_loss=validation,
        training_seed=seed,
        BC_seed=seed_bc,
        budget=C["bc_steps"],
    )
    atomic_save(state, path)
    return path, state


def build(task, method, seed):
    path, state = None, None
    if task == "T1":
        path, state = bc_checkpoint(
            seed, "diffusion" if method == "dppo_adapted" else "flow"
        )
    torch.manual_seed(seed)
    policy = actor(task)
    obs_size = policy.obs_dim
    if state:
        policy.load_state_dict(state["actor"])
    critic = Critic(obs_size, hidden_dims=(64, 64))
    if method == "dppo_adapted":
        policy = dppo.DPPO(policy)
    elif method == "reinflow_adapted":
        policy = reinflow.ReinFlow(policy)
    elif method == "policyflow_adapted":
        policy = baselines.PolicyFlow(policy)
    return policy, critic, state, path


def draw(policy, method, obs, random):
    if isinstance(policy, baselines.PolicyFlow):
        return policy.sample(obs, random)
    return generate(policy, method, obs, random, CHAIN)


def pendulum_step(states, torque):
    # Gymnasium 0.29.1 PendulumEnv.step, vectorized across independent episodes.
    theta, velocity = states[..., 0], states[..., 1]
    torque = np.clip(torque, -2.0, 2.0).astype(np.float64)
    angle = (theta + np.pi) % (2 * np.pi) - np.pi
    costs = angle**2 + 0.1 * velocity**2 + 0.001 * torque**2
    velocity = np.clip(velocity + (15 * np.sin(theta) + 3 * torque) * 0.05, -8.0, 8.0)
    return np.stack((theta + velocity * 0.05, velocity), axis=-1), -costs


def pendulum_obs(state):
    angle, velocity = state[..., 0], state[..., 1]
    return np.stack((np.cos(angle), np.sin(angle), velocity), axis=-1).astype(
        np.float32
    )


class Pendulum:
    def __init__(self, seed):
        self.g = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.physics = self.g.uniform(low=[-np.pi, -1.0], high=[np.pi, 1.0])
        self.steps = 0
        self.obs = pendulum_obs(self.physics)

    def step(self, action):
        self.physics, reward = pendulum_step(self.physics, action[0])
        self.steps += 1
        return pendulum_obs(self.physics), float(reward), False, self.steps >= 200, {}

    def chunk(self, actions, remaining, K):
        result = execute_chunk(
            self, 2 * np.tanh(actions.astype(np.float64)), K, C["gamma"], remaining
        )
        if result.truncated:
            self.reset()
        else:
            self.obs = result.observation
        return result

    def state(self):
        return dict(
            rng=self.g.bit_generator.state,
            physics=self.physics.copy(),
            steps=self.steps,
            obs=self.obs.copy(),
        )

    def restore(self, state):
        self.g.bit_generator.state = state["rng"]
        self.physics, self.steps, self.obs = (
            state["physics"].copy(),
            state["steps"],
            state["obs"].copy(),
        )


@lru_cache(maxsize=64)
def start_grid(seed, count):
    return np.stack([Grid(seed + i).env.pos for i in range(count)])


def eval_pool(task, seed):
    if task == "T1":
        values = contexts(C["T1_eval_contexts"], rng(seed)).numpy()
    elif task == "T2":
        values = start_grid(seed, C["T2_final_episodes"])
    else:
        values = np.stack(
            [Pendulum(seed + i).physics for i in range(C["pendulum_final_episodes"])]
        )
    return {
        "seed": seed,
        "sha256": __import__("hashlib").sha256(values.tobytes()).hexdigest(),
        "sampler_seed": seed + 10000,
        "observations": len(values),
    }


@torch.no_grad()
def evaluate(policy, config, final=False):
    task, seed = config.task, config.eval_seed
    random = rng(seed + 10000)
    if task == "T1":
        obs = contexts(C["T1_eval_contexts"], rng(seed))
        raw, _ = draw(policy, config.method, obs, random)
        return {"return": float(T1_reward(obs, raw).mean())}
    if task == "Pendulum-v1":
        count = C["pendulum_final_episodes"] if final else C["pendulum_eval_episodes"]
        state = np.stack([Pendulum(seed + i).physics for i in range(count)])
        rewards = np.zeros(count)
        for _ in range(100):
            raw, _ = draw(
                policy, config.method, torch.from_numpy(pendulum_obs(state)), random
            )
            moves = 2 * np.tanh(raw.numpy().astype(np.float64))
            for j in range(CHAIN.K):
                state, r = pendulum_step(state, moves[:, j, 0])
                rewards += r
        return {"return": float(rewards.mean())}
    count = C["T2_final_episodes"] if final else C["T2_eval_episodes"]
    pos = start_grid(seed, count).copy()
    positions, reward_table, done_table = grid_transitions()
    steps = np.zeros(count, dtype=int)
    rewards = np.zeros(count)
    success = np.zeros(count, dtype=bool)
    active = np.arange(count)
    while len(active):
        obs = torch.tensor((pos[active] - 12).astype(np.float32) / 12)
        raw, _ = draw(policy, config.method, obs, random)
        moves = raw[:, : CHAIN.K].clamp(-1, 1).round().long().numpy() + 1
        live = np.ones(len(active), dtype=bool)
        for k in range(CHAIN.K):
            ids = active[live]
            x, y = pos[ids].T
            dx, dy = moves[live, k].T
            reached = done_table[x, y, dx, dy]
            rewards[ids] += C["gamma"] ** steps[ids] * reward_table[x, y, dx, dy]
            pos[ids] = positions[x, y, dx, dy]
            steps[ids] += 1
            success[ids] |= reached
            live[live] = ~(reached | (steps[ids] >= 100))
        active = active[live]
    return {"return": float(rewards.mean()), "success": float(success.mean())}


@torch.no_grad()
def collect(problem, old, remaining):
    cfg, gen, critic = problem.config, problem.random, problem.critic
    size = min(remaining, C["rollout"])
    if cfg.task == "T1":
        obs = contexts(size, gen["environment"])
        raw, trace = draw(old, cfg.method, obs, gen["rollout"])
        ret = T1_reward(obs, raw)
        folds = torch.randperm(size, generator=gen["fold"]) % 2
        return (obs, raw, trace, ret - critic(obs), ret, size, size * CHAIN.K), folds
    rows = []
    used = 0
    while len(rows) < size and used < remaining:
        active = min(16, size - len(rows), math.ceil((remaining - used) / CHAIN.K))
        obs = torch.tensor(np.stack([e.obs for e in problem.envs[:active]]))
        raw, trace = draw(old, cfg.method, obs, gen["rollout"])
        scores = critic(obs)
        updates = []
        for i, e in enumerate(problem.envs[:active]):
            chunk = e.chunk(raw[i].numpy(), remaining - used, K=CHAIN.K)
            used += chunk.kappa
            episode = problem.episodes[i]
            if chunk.terminated or chunk.truncated:
                problem.episodes[i] = problem.next_episode
                problem.next_episode += 1
            updates.append((chunk, episode % 2))
        nv = critic(torch.tensor(np.stack([chunk.observation for chunk, _ in updates])))
        for i, (chunk, fold) in enumerate(updates):
            rows.append(
                (
                    i,
                    obs[i],
                    raw[i],
                    trace[i] if trace is not None else None,
                    scores[i].item(),
                    nv[i].item(),
                    chunk,
                    fold,
                )
            )
    gae = np.zeros(16)
    adv, ret = [], []
    for i, _, _, _, v, nv, chunk, _ in reversed(rows):
        discount = C["gamma"] ** chunk.kappa
        delta = chunk.reward + discount * nv * (not chunk.terminated) - v
        gae[i] = delta + discount * C["lambda"] ** chunk.kappa * gae[i] * (
            not (chunk.terminated or chunk.truncated)
        )
        adv.append(gae[i])
        ret.append(gae[i] + v)
    return (
        torch.stack([r[1] for r in rows]),
        torch.stack([r[2] for r in rows]),
        torch.stack([r[3] for r in rows]) if rows[0][3] is not None else None,
        torch.tensor(adv[::-1], dtype=torch.float32),
        torch.tensor(ret[::-1], dtype=torch.float32),
        used,
        used,
    ), torch.tensor([r[-1] for r in rows])


@torch.no_grad()
def pendulum_guide(chain, old, obs, trace, kernel, gen):
    stamp = perf_counter()
    calibration = gen["calibration"]
    coordinates = torch.rand((kernel.bank, 2), generator=calibration) * 2 - 1
    angle, speed = coordinates.unbind(1)
    synthetic = torch.stack(
        (torch.cos(torch.pi * angle), torch.sin(torch.pi * angle), 8 * speed), 1
    )
    calibration_trace, _ = chain.sample(old, synthetic, calibration)
    anchor = chain.innovations(old, obs, trace)
    shape = anchor.shape[1:]
    covariance, lower, diagnostics = shared_shape(
        chain, old, synthetic, calibration_trace, shape, kernel
    )
    mean = mean_vjp(chain, old, obs, trace, shape, covariance)
    guide_seconds = perf_counter() - stamp

    def score(innovations):
        path, error = physical(chain, old, obs, trace, innovations, "partial")
        vector = innovations.flatten(1).double()
        log_weight = -0.5 * (
            error.double().square().sum(1) + vector.square().sum(1)
        ) - guide_logpdf(vector, mean, lower)
        return path, log_weight

    _, current_weight = score(anchor)
    state = trace
    paths, accepts = [trace], []
    for _ in range(kernel.M - 1):
        noise = torch.randn(mean.shape, generator=gen["posterior"], dtype=mean.dtype)
        proposal = (mean + noise @ lower.T).reshape_as(anchor).to(anchor.dtype)
        candidate, weight = score(proposal)
        accepted = torch.rand(
            len(obs), generator=gen["posterior"], dtype=torch.float64
        ).log() < (weight - current_weight).clamp(max=0.0)
        state = torch.where(accepted[:, None, None, None], candidate, state)
        current_weight = torch.where(accepted, weight, current_weight)
        paths.append(state)
        accepts.append(accepted)
    states = torch.stack(paths, 1)
    weights = torch.full((len(obs), kernel.M), 1 / kernel.M, dtype=torch.float64)
    return (
        states,
        weights,
        dict(
            diagnostics,
            guide_seconds=guide_seconds,
            posterior_seconds=perf_counter() - stamp,
            acceptance=float(torch.stack(accepts).double().mean()),
            movement=float((states - trace[:, None]).double().square().mean().sqrt()),
        ),
    )


class Density(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs, states):
        return candidate_log_density(CHAIN, self.policy, obs, states, TERMINAL)


class Problem:
    def __init__(self, config):
        self.config = config
        self.actor, self.critic, bc, path = build(
            config.task, config.method, config.seed
        )
        self.opt = torch.optim.Adam(self.actor.parameters(), lr=config.lr)
        self.value_opt = torch.optim.Adam(self.critic.parameters(), lr=0.001)
        self.random = {
            n: rng(config.seed + i)
            for i, n in enumerate(
                [
                    "environment",
                    "rollout",
                    "optimization",
                    "posterior",
                    "calibration",
                    "fold",
                ],
                1,
            )
        }
        env_type = Grid if config.task == "T2" else Pendulum
        self.envs = (
            [env_type(config.seed * 31 + i) for i in range(16)]
            if config.task != "T1"
            else []
        )
        self.episodes = list(range(16))
        self.next_episode = 16
        self.progress = 0
        self.train_seconds = 0.0
        self.heads = (
            CrossFittedGate(
                self.actor.obs_dim + CHAIN.K * self.actor.action_dim,
                config.seed + 777,
                config.head_steps,
            )
            if config.head_steps
            else None
        )
        self.provenance = dict(
            dataset_sha256=bc["data_sha256"] if bc else None,
            bc_sha256=sha256(path) if path else None,
            bc_seconds=bc["wall_seconds"] if bc else None,
            BC_seed=bc["BC_seed"] if bc else None,
            eval_pool=eval_pool(config.task, config.eval_seed),
            environment=task_hash(config.task)
            if config.task in ("T1", "T2")
            else digest(inspect.getsource(PendulumEnv)),
            sampler="method-specific v2 and pinned adapters"
            if config.method in PAPERS
            else "strict H4 K2 L4 sigma=.05",
            actor_parameters=sum(
                p.numel() for p in self.actor.parameters() if p.requires_grad
            ),
        )

    def posterior(self, chain, old, obs, trace, kernel, gen):
        if (
            self.config.task == "Pendulum-v1"
            and getattr(kernel, "kind", "") == "shared_rank"
        ):
            return pendulum_guide(chain, old, obs, trace, kernel, gen)
        return propose(
            chain,
            old,
            obs,
            trace,
            kernel,
            self.config.task,
            gen["posterior"],
            gen["calibration"],
        )

    def trust(self, old, batch):
        start = perf_counter()
        obs, _, trace, adv, ret, _, _ = batch
        method = self.config.method
        if method.endswith("M1"):
            states = trace[:, None]
            details = {}
        else:
            kernel = METHODS.get(self.config.backend, Kernel("global_1", 1, M=4))
            states, _, details = self.posterior(
                CHAIN, old, obs, trace, kernel, self.random
            )
        obs, states = obs.detach(), states.detach()
        density = Density(self.actor)
        names, params = zip(*density.named_parameters())

        def compute(theta):
            return torch.func.functional_call(
                density, dict(zip(names, theta)), (obs, states)
            )

        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        details["setup_and_posterior_seconds"] = perf_counter() - start
        details.update(
            trust_step(
                params,
                compute,
                adv,
                self.config.radius,
                method.startswith("posterior_bound"),
            )
        )
        start = perf_counter()
        self.value_opt.zero_grad()
        value = (self.critic(obs) - ret).square().mean()
        value.backward()
        torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), 1, error_if_nonfinite=True
        )
        self.value_opt.step()
        details.update(critic_seconds=perf_counter() - start, optimizer_steps=1)
        return details

    def learned_gate(self, old, batch, folds):
        obs, raw, trace, adv, ret, _, _ = batch
        transform = raw[:, : CHAIN.K]
        if self.config.task == "Pendulum-v1":
            y = 2 * transform.tanh()
        else:
            y = transform.clamp(-1, 1)
            if self.config.task == "T2":
                y = y.round()
        inputs = torch.cat((obs, y.flatten(1)), 1)
        off = CHAIN.log_density(old, obs, trace, TERMINAL).detach()
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        stats = {"head_seconds": 0.0, "label_seconds": 0.0, "optimizer_steps": 0}
        for _ in range(C["epochs"]):
            batches = torch.randperm(
                len(obs), generator=self.random["optimization"]
            ).split(C["minibatch"])
            for ix in batches:
                if len(ix) < 2:
                    continue
                log_r = (
                    CHAIN.log_density(self.actor, obs[ix], trace[ix], TERMINAL)
                    - off[ix]
                )
                if self.heads is None:
                    loss = -(log_r.exp() * adv[ix]).mean()
                else:
                    mark = perf_counter()
                    with torch.no_grad():
                        exact = (
                            CHAIN.log_density(self.actor, obs, trace, TERMINAL) - off
                        ).exp()
                    stats["label_seconds"] += perf_counter() - mark
                    mark = perf_counter()
                    predictions = self.heads.predict(inputs, folds, exact)
                    stats["head_seconds"] += perf_counter() - mark
                    loss = gate_loss(log_r, predictions[ix], adv[ix])
                self.opt.zero_grad()
                self.value_opt.zero_grad()
                (
                    loss + 0.5 * (self.critic(obs[ix]) - ret[ix]).square().mean()
                ).backward()
                torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), 1, error_if_nonfinite=True
                )
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), 1, error_if_nonfinite=True
                )
                self.opt.step()
                self.value_opt.step()
                stats["optimizer_steps"] += 1
        return stats

    def update(self, remaining):
        start = perf_counter()
        old = copy.deepcopy(self.actor).eval().requires_grad_(False)
        batch, folds = collect(self, old, remaining)
        sampling = perf_counter() - start
        n = batch[-2]
        config = self.config
        if config.schedule == "linear":
            fraction = (
                self.train_seconds / config.seconds
                if config.seconds
                else (self.progress + n - 1) / config.budget
            )
            rate = config.lr * max(0.0, 1 - fraction)
            self.opt.param_groups[0]["lr"] = rate
            if config.method == "fpo_adapted":
                self.value_opt.param_groups[0]["lr"] = rate
        if config.method.startswith(("joint_KL", "posterior_bound")):
            stats = self.trust(old, batch)
        elif self.heads or config.method == "unclipped_terminal":
            stats = self.learned_gate(old, batch, folds)
        elif config.method in ("flowdppo_adapted", "policyflow_adapted"):
            stats = baselines.update(
                self.actor,
                self.critic,
                self.opt,
                self.value_opt,
                old,
                batch,
                CHAIN,
                config.method,
                self.random,
            )
        else:
            kernel = METHODS.get(config.method)
            stats = old_update(
                self.actor,
                self.critic,
                self.opt,
                self.value_opt,
                old,
                batch,
                CHAIN,
                config.method,
                kernel,
                self.random,
                f"v3-{self.progress}",
                self.config.key,
                proposal=self.posterior if kernel else None,
                settings=SETTINGS,
            )
        self.progress += n
        self.train_seconds += perf_counter() - start
        return n, {**stats, "sampling_seconds": sampling}

    def observe(self, final=False):
        return evaluate(self.actor, self.config, final)

    def state_dict(self):
        return dict(
            actor=self.actor.state_dict(),
            critic=self.critic.state_dict(),
            opt=self.opt.state_dict(),
            value_opt=self.value_opt.state_dict(),
            rng={k: g.get_state() for k, g in self.random.items()},
            envs=[e.state() for e in self.envs],
            episodes=self.episodes.copy(),
            next_episode=self.next_episode,
            progress=self.progress,
            train_seconds=self.train_seconds,
            heads=self.heads.state_dict() if self.heads else None,
        )

    def load_state_dict(self, state):
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.opt.load_state_dict(state["opt"])
        self.value_opt.load_state_dict(state["value_opt"])
        for k, g in self.random.items():
            g.set_state(state["rng"][k])
        for e, s in zip(self.envs, state["envs"]):
            e.restore(s)
        for name in ("episodes", "next_episode", "progress", "train_seconds"):
            setattr(self, name, state[name])
        if self.heads:
            self.heads.load_state_dict(state["heads"])
