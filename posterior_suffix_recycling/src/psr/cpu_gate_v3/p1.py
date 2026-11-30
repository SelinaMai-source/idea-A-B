"""Independent linear Gaussian tasks with exact X, U and Y distributions."""

from dataclasses import dataclass
import copy

import numpy as np
import torch

from psr.cpu_gate.posterior import Kernel, candidates
from psr.samplers.strict import Chain, ppo_loss
from .common import C, rng
from .objectives import CrossFittedGate, gate_loss, logmean, ppo_gate, trust_step

DT = torch.float64
SIGMA = 0.35
TRANSITION = torch.tensor(
    [
        [0.46, 0.0, 0.18, 0.0],
        [0.0, 0.46, 0.0, 0.14],
        [0.14, 0.0, 0.44, 0.0],
        [0.0, 0.11, 0.0, 0.44],
    ],
    dtype=DT,
)
SHIFT = torch.tensor([[0.5, 0.0], [0.0, 0.5], [1.5, 0.0], [0.0, 0.3]], dtype=DT)
CHAIN = Chain(L=3, K=1, sigma=SIGMA)
HORIZON = 24
METHODS = [
    "terminal",
    "global_1",
    "exact_U",
    "exact_Y",
    "oracle_gate",
    "unclipped",
    "joint_KL_M1",
    "joint_KL_M4",
    "posterior_bound_M4",
]


def features(obs):
    return torch.cat((torch.ones_like(obs[:, :1]), obs), 1)


class Actor(torch.nn.Module):
    H, action_dim = 2, 2

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(3, 2, dtype=DT))

    def forward(self, z, t, obs):
        flat = z.flatten(1)
        return (
            CHAIN.L
            * (flat @ TRANSITION.T + features(obs) @ self.weight @ SHIFT.T - flat)
        ).reshape_as(z)


@dataclass(frozen=True)
class Gaussian:
    index: torch.Tensor
    lower: torch.Tensor
    design: torch.Tensor

    def whiten(self, path):
        return torch.linalg.solve_triangular(
            self.lower, path[..., self.index].unsqueeze(-1), upper=False
        ).squeeze(-1)

    def log_kernel(self, path):
        return -0.5 * path.square().sum(-1)

    def mean(self, design_input, weight):
        return design_input @ weight @ self.design.T

    def score(self, whitened, design_input, weight):
        return self.log_kernel(whitened - self.mean(design_input, weight))

    def kl(self, design_input, change):
        return 0.5 * self.mean(design_input, change).square().sum(-1).mean()


class Laws:
    def __init__(self):
        basis = torch.eye(4 * (CHAIN.L + 1), dtype=DT)
        noise = [basis[:4]]
        drift = [torch.zeros_like(SHIFT)]
        for layer in range(CHAIN.L):
            noise.append(
                TRANSITION @ noise[-1]
                + SIGMA * basis[4 * (layer + 1) : 4 * (layer + 2)]
            )
            drift.append(TRANSITION @ drift[-1] + SHIFT)
        weights = torch.cat(noise)
        cov = weights @ weights.T
        self.cov = cov
        self.drift = torch.cat(drift)
        self.noise = weights
        indices = {
            "full": torch.arange(16),
            "X": torch.arange(14),
            "U": torch.tensor([0, 1, 4, 5, 8, 9, 12, 13]),
            "Y": torch.tensor([12, 13]),
        }
        self.laws = {}
        for name, idx in indices.items():
            lower = torch.linalg.cholesky(cov[idx][:, idx])
            des = torch.linalg.solve_triangular(lower, self.drift[idx], upper=False)
            self.laws[name] = Gaussian(idx, lower, des)
        u = indices["U"]
        missing = torch.tensor([2, 3, 6, 7, 10, 11])
        self.conditional_map = torch.cholesky_solve(
            cov[u][:, missing], self.laws["U"].lower
        ).T
        post_cov = cov[missing][:, missing] - self.conditional_map @ cov[u][:, missing]
        self.conditional_chol = torch.linalg.cholesky(post_cov)
        self.conditional_missing = missing

    def posterior(self, old, obs, trace, gen, M=4):
        expanded = trace[:, None].expand(-1, M, -1).clone()
        u = self.laws["U"].index
        v = self.conditional_missing
        mean = features(obs) @ old.weight.detach() @ self.drift.T
        conditional = mean[:, v] + (trace[:, u] - mean[:, u]) @ self.conditional_map.T
        innovations = torch.randn(len(obs), M - 1, len(v), dtype=DT, generator=gen)
        expanded[:, 1:, v] = (
            conditional[:, None] + innovations @ self.conditional_chol.T
        )
        return expanded


def targets(obs):
    return 0.75 + obs * 0.8


class Sequential:
    def __init__(self, seed):
        self.gen = rng(seed)
        self.obs = torch.randn(16, 2, dtype=DT, generator=self.gen)
        self.steps = torch.zeros(16, dtype=torch.int64)
        self.episodes = torch.arange(16, dtype=torch.int64)
        self.next_episode = 16

    @staticmethod
    def step(state, action, noise):
        reward = -(state.square().sum(1) + 0.12 * action.square().sum(1))
        return reward, 0.8 * state + 0.24 * action + 0.10 * noise

    def state_dict(self):
        return {k: v for k, v in vars(self).items() if k != "gen"} | {
            "rng": self.gen.get_state()
        }

    def load_state_dict(self, state):
        for k, v in state.items():
            if k == "rng":
                self.gen.set_state(v)
            else:
                setattr(self, k, v)


@dataclass
class Batch:
    obs: torch.Tensor
    trace: torch.Tensor
    advantage: torch.Tensor
    ret: torch.Tensor
    groups: torch.Tensor


@torch.no_grad()
def sample(old, critic, state, n, random):
    if state is None:
        obs = torch.rand(n, 2, dtype=DT, generator=random["context"]) * 2 - 1
        trace, _ = CHAIN.sample(old, obs, random["rollout"])
        reward = -(trace[:, -1, 0] - targets(obs)).square().sum(1)
        return Batch(
            obs,
            trace.flatten(1),
            reward - critic(obs),
            reward,
            torch.randperm(n, generator=random["fold"]) % 2,
        )
    chunks = []
    left = n
    while left:
        active = min(16, left)
        obs = state.obs[:active].clone()
        groups = state.episodes[:active].clone() % 2
        trace, _ = CHAIN.sample(old, obs, random["rollout"])
        reward, nxt = state.step(
            obs, trace[:, -1, 0], torch.randn(obs.shape, dtype=DT, generator=state.gen)
        )
        state.steps[:active] += 1
        done = state.steps[:active] >= HORIZON
        values = critic(obs)
        delta = reward + C["gamma"] * critic(nxt) * ~done - values
        chunks.append((obs, trace.flatten(1), delta, values, done, groups))
        state.obs[:active] = nxt
        amount = int(done.sum())
        if amount:
            state.obs[:active][done] = torch.randn(
                amount, 2, dtype=DT, generator=state.gen
            )
            state.episodes[:active][done] = torch.arange(
                state.next_episode, state.next_episode + amount
            )
            state.next_episode += amount
            state.steps[:active][done] = 0
        left -= active
    gae = torch.zeros(16, dtype=DT)
    advantage, rets = [], []
    for _, _, delta, val, done, _ in reversed(chunks):
        active = len(done)
        gae[active:] = 0.0
        gae[:active] = delta + C["gamma"] * C["lambda"] * gae[:active] * ~done
        advantage.append(gae[:active].clone())
        rets.append(gae[:active] + val)
    o, z, _, _, _, g = zip(*chunks)
    return Batch(
        torch.cat(o),
        torch.cat(z),
        torch.cat(advantage[::-1]),
        torch.cat(rets[::-1]),
        torch.cat(g),
    )


@torch.no_grad()
def evaluate(actor, task, evaluation_seed):
    g = rng(evaluation_seed)
    laws = Laws()
    if task == "LinearContext":
        obs = torch.rand(1024, 2, dtype=DT, generator=g) * 2 - 1
        mu = features(obs) @ actor.weight @ laws.drift[-4:-2].T
        trace_var = laws.cov[-4:-2, -4:-2].trace()
        return float(-(mu - targets(obs)).square().sum(1).mean() - trace_var)
    obs = torch.randn(128, 2, dtype=DT, generator=g)
    value = torch.zeros(128, dtype=DT)
    for i in range(HORIZON):
        noise = torch.randn(128, 16, dtype=DT, generator=g)
        action = (noise @ laws.noise[-4:-2].T) + features(
            obs
        ) @ actor.weight @ laws.drift[-4:-2].T
        reward, obs = Sequential.step(
            obs, action, torch.randn(obs.shape, dtype=DT, generator=g)
        )
        value += C["gamma"] ** i * reward
    return float(value.mean())


def fit(actor, critic, opt, value_opt, old, batch, laws, config, random, heads=None):
    from time import perf_counter

    start = perf_counter()
    adv = batch.advantage
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    method = config.method
    is_trust = method.endswith(("KL_M1", "KL_M4", "bound_M4"))
    name = {"exact_U": "U", "exact_Y": "Y"}.get(method, "X")
    law = laws.laws[name]
    base = batch.trace[:, None]
    with torch.no_grad():
        if method == "global_1":
            states, _, diag = candidates(
                CHAIN,
                old,
                batch.obs,
                batch.trace.reshape(-1, 4, 2, 2),
                Kernel("global_1", 1, M=4),
                random["posterior"],
            )
            base = states.flatten(2)
        elif is_trust and method != "joint_KL_M1":
            base = laws.posterior(old, batch.obs, batch.trace, random["posterior"])
        whitened = law.whiten(base)
        x = features(batch.obs)
        old_weight = old.weight.detach()
        old_lp = law.score(whitened, x[:, None], old_weight)
        outcome = laws.laws["Y"]
        y_whitened = outcome.whiten(batch.trace)
        y_old = outcome.score(y_whitened, x, old_weight)
    diag = {"posterior_and_density_setup_seconds": perf_counter() - start}

    def exact_kl(before, after):
        change = after[0] - before[0]
        return {
            f"exact_KL_{k}": float(item.kl(x, change)) for k, item in laws.laws.items()
        }

    if is_trust:
        diag.update(
            trust_step(
                tuple(actor.parameters()),
                lambda theta: law.score(whitened, x[:, None], theta[0]),
                adv,
                config.radius,
                method == "posterior_bound_M4",
                exact_kl,
            )
        )
        value_opt.zero_grad()
        (critic(batch.obs) - batch.ret).square().mean().backward()
        value_opt.step()
        diag["optimizer_steps"] = 1
        return diag

    diagnostics = []
    start = perf_counter()
    for _ in range(C["epochs"]):
        order = torch.randperm(len(adv), generator=random["optimizer"])
        for ix in order.split(C["minibatch"]):
            if len(ix) < 2:
                continue
            opt.zero_grad()
            value_opt.zero_grad()
            if heads is None:
                ratio = logmean(
                    law.score(whitened[ix], x[ix, None], actor.weight) - old_lp[ix]
                )
                if method == "oracle_gate":
                    y = (
                        outcome.score(y_whitened[ix], x[ix], actor.weight) - y_old[ix]
                    ).exp()
                    loss = gate_loss(ratio, y, adv[ix], C["clip"])
                    diagnostics.append(
                        float(
                            (ppo_gate(y, adv[ix]) != ppo_gate(ratio.exp(), adv[ix]))
                            .double()
                            .mean()
                        )
                    )
                elif method == "unclipped":
                    loss = -(ratio.exp() * adv[ix]).mean()
                else:
                    loss = ppo_loss(ratio, adv[ix], C["clip"])
            else:
                stamp = perf_counter()
                with torch.no_grad():
                    ratios = (
                        (law.score(whitened, x[:, None], actor.weight) - old_lp)
                        .squeeze(1)
                        .exp()
                    )
                diag["label_seconds"] = (
                    diag.get("label_seconds", 0.0) + perf_counter() - stamp
                )
                stamp = perf_counter()
                predictions = heads.predict(
                    torch.cat((batch.obs, batch.trace[:, -4:-2]), 1),
                    batch.groups,
                    ratios,
                )
                diag["head_seconds"] = (
                    diag.get("head_seconds", 0.0) + perf_counter() - stamp
                )
                z = (
                    law.score(whitened[ix], x[ix, None], actor.weight) - old_lp[ix]
                ).squeeze(1)
                loss = gate_loss(z, predictions[ix], adv[ix], C["clip"])
                with torch.no_grad():
                    truth = (
                        outcome.score(y_whitened[ix], x[ix], actor.weight) - y_old[ix]
                    ).exp()
                    diagnostics.append(
                        float(
                            (
                                ppo_gate(truth, adv[ix])
                                != ppo_gate(predictions[ix], adv[ix])
                            )
                            .double()
                            .mean()
                        )
                    )
            value = (critic(batch.obs[ix]) - batch.ret[ix]).square().mean()
            (loss + 0.5 * value).backward()
            torch.nn.utils.clip_grad_norm_(
                actor.parameters(), 1, error_if_nonfinite=True
            )
            torch.nn.utils.clip_grad_norm_(
                critic.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            value_opt.step()
            diag["optimizer_steps"] = diag.get("optimizer_steps", 0) + 1
    diag["optimization_including_gate_seconds"] = perf_counter() - start
    if diagnostics:
        diag["marginal_gate_disagreement"] = float(np.mean(diagnostics))
    with torch.no_grad():
        diag.update(exact_kl((old_weight,), (actor.weight,)))
    return diag


class Problem:
    def __init__(self, config):
        from psr.models.flow import Critic

        torch.manual_seed(config.seed)
        self.actor = Actor()
        self.critic = Critic(2, hidden_dims=(32, 32)).double()
        self.state = (
            Sequential(config.seed + 31) if config.task == "LinearSequence" else None
        )
        self.laws = Laws()
        self.heads = (
            CrossFittedGate(4, config.seed + 37, config.head_steps)
            if config.head_steps
            else None
        )
        self.config = config
        self.opt = torch.optim.Adam(self.actor.parameters(), lr=config.lr)
        self.value_opt = torch.optim.Adam(self.critic.parameters(), lr=0.002)
        self.random = {
            k: rng(config.seed + i)
            for i, k in enumerate(
                ["context", "rollout", "posterior", "optimizer", "fold"], 1
            )
        }
        self.provenance = {
            "model": "fixed linear Gaussian A, B and covariance",
            "data": None,
            "fixed_evaluation_seed": config.eval_seed,
        }

    def update(self, remaining):
        old = copy.deepcopy(self.actor).requires_grad_(False)
        n = min(C["rollout"], remaining)
        batch = sample(old, self.critic, self.state, n, self.random)
        stats = fit(
            self.actor,
            self.critic,
            self.opt,
            self.value_opt,
            old,
            batch,
            self.laws,
            self.config,
            self.random,
            self.heads,
        )
        return n, stats

    def observe(self, final=False):
        return {"return": evaluate(self.actor, self.config.task, self.config.eval_seed)}

    def state_dict(self):
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "opt": self.opt.state_dict(),
            "vopt": self.value_opt.state_dict(),
            "rng": {k: g.get_state() for k, g in self.random.items()},
            "task": self.state.state_dict() if self.state else None,
            "heads": self.heads.state_dict() if self.heads else None,
        }

    def load_state_dict(self, state):
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.opt.load_state_dict(state["opt"])
        self.value_opt.load_state_dict(state["vopt"])
        for k, g in self.random.items():
            g.set_state(state["rng"][k])
        if self.state:
            self.state.load_state_dict(state["task"])
        if self.heads:
            self.heads.load_state_dict(state["heads"])
