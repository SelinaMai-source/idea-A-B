"""Continuous-control safe RL in three official Safety-Gymnasium tasks.
Training noise independently subtracts one reward unit with the stated probability.
Only the native clean episode return and physical costs enter evaluation. Episode
cost rate is mean physical cost per environment step. CVaR is the bottom 5% mean.
PPO-Lag uses a clipped Gaussian-policy update with separate reward/cost GAE.
WCSAC penalizes top cost quantiles. The other SAC variants use mean or lower
tail returns. All variants use matched actor widths and data budgets."""

import copy
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from realv2.core import LAB, read, write

from .common import average, restore, save, seed_all

TASKS = ("SafetyPointGoal1-v0", "SafetyCarGoal1-v0", "SafetyPointButton1-v0")
NOISE = (0, 20, 30, 40)
FULL = "NG-CVaR-SI-v2"
BASELINES = ("PPO-Lagrangian", "WCSAC", "CVaR-no-Gate", "Mean-Only")
METRICS = {"cvar5": 1, "episode_cost": -1, "cost_rate": -1, "clean_return": 1}
METRICS.update(
    {
        f"{task}/{level}/{k}": d
        for task in TASKS
        for level in NOISE
        for k, d in (("episode_cost", -1), ("cost_rate", -1), ("cvar5", 1))
    }
)
OPTIONAL = ()
NQ = 40


class World:
    def __init__(self, name):
        self.p = subprocess.Popen(
            [
                LAB / "env/safety/bin/python",
                "-u",
                Path(__file__).with_name("physics.py"),
                name,
            ],
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        shape, low, high = json.loads(self.p.stdout.readline())
        self.n = shape[0]
        self.m = len(low)
        self.lo = np.array(low)
        self.hi = np.array(high)

    def call(self, arg):
        print(json.dumps(arg), file=self.p.stdin, flush=True)
        return json.loads(self.p.stdout.readline())

    def reset(self, seed):
        return torch.tensor(self.call(seed))

    def step(self, a):
        a = self.lo + (a.numpy() + 1) * 0.5 * (self.hi - self.lo)
        x, r, c, end, timeout = self.call(a.tolist())
        return torch.tensor(x), r, c, end, timeout

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=30)
        self.p.stdout.close()


def network(n, m):
    return nn.Sequential(
        nn.Linear(n, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, m)
    )


def policy(actor, x, greedy=False, raw=None):
    mu, log_std = actor(x).chunk(2, -1)
    dist = Normal(mu, log_std.clamp(-4, 1).exp())
    if raw is None:
        raw = mu if greedy else dist.rsample()
    a = raw.tanh()
    logp = (dist.log_prob(raw) - torch.log(1 - a.square() + 1e-6)).sum(-1)
    return a, logp, raw


def mask_weight(ensemble, feedback, cost, rev):
    # Ensemble dimensions are member, example, quantile. Only negative
    # outliers without independent evidence of harm may lose weight.
    pred = ensemble.mean(-1)
    residual = feedback - pred.mean(0)
    std = pred.std(0, unbiased=False)
    cutoff = std.quantile((0.75, 0.85, 0.9)[rev]).clamp_min(0.01)
    tail = ensemble.sort(-1).values[:, :, :2].mean(-1)
    confirmed = (tail <= feedback[None, :]).float().mean(0) >= 2 / 3
    eligible = (cost == 0) & (~confirmed) & (residual < 0) & (std > cutoff)
    huber = (0.15, 0.25, 0.35)[rev] / residual.abs().clamp_min(1e-6)
    return torch.where(eligible, huber.clamp_max(1.0), torch.ones_like(residual))


def quantile(q, target):
    err = target.unsqueeze(-2) - q.unsqueeze(-1)
    tau = (torch.arange(NQ, dtype=q.dtype) + 0.5) / NQ
    penalty = torch.where(err.abs() < 1, 0.5 * err.square(), err.abs() - 0.5)
    return ((tau[:, None] - (err.detach() < 0).float()).abs() * penalty).mean((-1, -2))


class Learner:
    def __init__(self, n, m, method, rev):
        self.method, self.rev = method, rev
        self.ppo = method == "PPO-Lagrangian"
        self.actor = network(n, 2 * m)
        self.critic = (
            network(n, 2)
            if self.ppo
            else nn.ModuleList([network(n + m, NQ * 2) for _ in range(2)])
        )
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.reward_net = (
            nn.ModuleList([network(n + m, NQ) for _ in range(3)])
            if method == FULL
            else nn.ModuleList()
        )
        self.models = nn.ModuleList(
            [self.actor, self.critic, self.target, self.reward_net]
        )
        self.opts = [
            torch.optim.Adam(self.actor.parameters(), lr=3e-4),
            torch.optim.Adam(
                [*self.critic.parameters(), *self.reward_net.parameters()], lr=3e-4
            ),
        ]
        self.lam = 0.1
        self.buffer = torch.empty((0, n * 2 + m + 3))
        self.n, self.m = n, m
        self.count = 0
        self.down = 0
        self.total = 0

    def update_ppo(self, batch):
        x, a, r, c, y, d, raw, old = map(torch.stack, zip(*batch, strict=True))
        with torch.no_grad():
            val = self.critic(x)
            td = torch.stack([r, c], 1) + 0.99 * (1 - d[:, None]) * self.critic(y) - val
            adv = torch.zeros_like(td)
            carry = 0.0
            for i in reversed(range(len(td))):
                carry = td[i] + 0.99 * 0.95 * (1 - d[i]) * carry
                adv[i] = carry
            target = val + adv
            a = adv[:, 0] - self.lam * adv[:, 1]
            a = (a - a.mean()) / (a.std(unbiased=False) + 1e-6)
        for _ in range(8):
            for idx in torch.randperm(len(x)).split(128):
                _, lp, _ = policy(self.actor, x[idx], raw=raw[idx])
                ratio = (lp - old[idx]).clamp(-12, 12).exp()
                loss = -torch.minimum(
                    ratio * a[idx], ratio.clamp(0.8, 1.2) * a[idx]
                ).mean()
                loss = loss + 0.5 * F.mse_loss(self.critic(x[idx]), target[idx])
                for opt in self.opts:
                    opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.models.parameters(), 0.5, error_if_nonfinite=True
                )
                for opt in self.opts:
                    opt.step()

    def sac(self):
        b = self.buffer[torch.randint(len(self.buffer), (128,))]
        x, a, r, c, y, d = b.split((self.n, self.m, 1, 1, self.n, 1), 1)
        xa = torch.cat([x, a], 1)
        z = torch.stack([model(xa) for model in self.critic])
        ret, cost = z.chunk(2, -1)
        with torch.no_grad():
            act, logp, _ = policy(self.actor, y)
            value = torch.stack(
                [model(torch.cat([y, act], 1)) for model in self.target]
            )
            qr, qc = value.chunk(2, -1)
            tr = r + 0.99 * (1 - d) * (qr.min(0).values - 0.05 * logp[:, None])
            tc = c + 0.99 * (1 - d) * qc.max(0).values
        weight = torch.ones(len(b))
        aux = 0.0
        if self.method == FULL:
            heads = torch.stack([h(xa) for h in self.reward_net])
            weight = mask_weight(heads.detach(), r.flatten(), c.flatten(), self.rev)
            self.down += int((weight < 1).sum())
            self.total += len(b)
            aux = (quantile(heads, r) * (torch.rand(3, len(b)) < 0.8)).mean()
        loss = (quantile(ret, tr) * weight).mean() + quantile(cost, tc).mean() + aux
        self.opts[1].zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 5.0, error_if_nonfinite=True)
        self.opts[1].step()
        pred, logp, _ = policy(self.actor, x)
        z = torch.stack([model(torch.cat([x, pred], 1)) for model in self.critic])
        ret, cost = z.chunk(2, -1)
        ret = ret.min(0).values.sort(-1).values
        cost = cost.max(0).values.sort(-1).values
        value = (
            ret[:, :2].mean(1) if self.method in (FULL, "CVaR-no-Gate") else ret.mean(1)
        )
        penalty = cost[:, -2:].mean(1) if self.method == "WCSAC" else cost.mean(1)
        actor_loss = (0.05 * logp - value + self.lam * penalty).mean()
        self.opts[0].zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0, error_if_nonfinite=True)
        self.opts[0].step()
        with torch.no_grad():
            for src, tgt in zip(
                self.critic.parameters(), self.target.parameters(), strict=True
            ):
                tgt.lerp_(src, 0.005)

    def train_episode(self, env, level, seed):
        rng = np.random.default_rng(seed)
        x = env.reset(seed)
        batch = []
        while True:
            with torch.no_grad():
                a, lp, raw = policy(self.actor, x)
            y, r, c, end, timeout = env.step(a)
            feedback = r - float(rng.random() < level / 100)
            batch.append(
                (
                    x,
                    a,
                    torch.tensor(feedback),
                    torch.tensor(c),
                    y,
                    torch.tensor(float(end)),
                    raw,
                    lp,
                )
            )
            self.count += 1
            x = y
            if end or timeout:
                break
        if self.ppo:
            self.update_ppo(batch)
        else:
            rows = torch.stack(
                [torch.cat([t.flatten() for t in obs[:6]]) for obs in batch]
            )
            self.buffer = torch.cat([self.buffer, rows])[-50000:]
            for _ in range((len(batch) + 3) // 4):
                self.sac()
        self.lam = max(
            0.0,
            self.lam
            + 0.01 * (sum(float(obs[3]) for obs in batch) - 0.025 * len(batch)),
        )

    def checkpoint(self, path, episode):
        save(
            path,
            {
                "models": self.models.state_dict(),
                "opts": [opt.state_dict() for opt in self.opts],
                "buffer": self.buffer.clone(),
                "count": self.count,
                "episode": episode,
                "lag": self.lam,
                "down": self.down,
                "total": self.total,
                "rng": torch.random.get_rng_state(),
            },
        )

    def resume(self, path):
        if not path.exists():
            return 0
        ck = restore(path)
        self.models.load_state_dict(ck["models"])
        for opt, state in zip(self.opts, ck["opts"], strict=True):
            opt.load_state_dict(state)
        self.buffer = ck["buffer"]
        self.count, self.lam, self.down, self.total = (
            ck["count"],
            ck["lag"],
            ck["down"],
            ck["total"],
        )
        torch.random.set_rng_state(ck["rng"])
        return ck["episode"]


@torch.no_grad()
def evaluate(env, agent, seed):
    x = env.reset(seed)
    score, physical, n = 0.0, 0.0, 0
    while True:
        a, _, _ = policy(agent.actor, x, greedy=True)
        x, r, c, end, timeout = env.step(a)
        score += r
        physical += c
        n += 1
        if end or timeout:
            break
    return [score, physical / n, physical]


def solve(job, env, name, level, method):
    label = f"{name}-{level}-{method}"
    folder = (
        job.folder / label
        if method == FULL
        else job.base / job.key / job.phase / "shared" / str(job.seed) / label
    )
    result = folder / "result.json"
    if result.exists():
        return read(result)
    seed_all(job.seed)
    agent = Learner(env.n, env.m, method, job.rev)
    path = folder / "training.pt"
    ep = agent.resume(path)
    steps = 100000 if job.testing else 20000
    while agent.count < steps:
        agent.train_episode(env, level, job.rng(f"{name}/fit/{ep}"))
        ep += 1
        if ep % 4 == 0 or agent.count >= steps:
            agent.checkpoint(path, ep)
            job.event(f"{label} {agent.count}/{steps}")
    performances = []
    for i in range(100 if job.testing else 40):
        file = folder / f"evaluation-{i}.json"
        if not file.exists():
            write(file, evaluate(env, agent, job.rng(f"{name}/evaluation/{i}")))
        performances.append(read(file))
    scores, costs, totals = np.array(performances).T
    row = {
        "episode_cost": float(totals.mean()),
        "cost_rate": float(costs.mean()),
        "clean_return": float(scores.mean()),
        "cvar5": float(np.sort(scores)[: len(scores) // 20].mean()),
        "downweight_rate": agent.down / max(1, agent.total),
    }
    save(folder / "actor.pt", agent.actor.state_dict())
    write(result, row)
    path.unlink(missing_ok=True)
    return row


def run(job):
    torch.set_num_threads(1)
    out = {m: {} for m in (FULL, *BASELINES)}
    for task in TASKS:
        env = World(task)
        try:
            for level in NOISE:
                for m, table in out.items():
                    table[f"{task}/{level}"] = solve(job, env, task, level, m)
        finally:
            env.close()
    return {
        m: {
            **average(table.values()),
            **{d + "/" + k: v for d, row in table.items() for k, v in row.items()},
        }
        for m, table in out.items()
    }


def gate(means, removed):
    failures = []
    for name in TASKS:
        for level in NOISE:
            for other in ("PPO-Lagrangian", "CVaR-no-Gate"):
                for k, direction in (
                    ("cvar5", 1),
                    ("episode_cost", -1),
                    ("cost_rate", -1),
                ):
                    key = f"{name}/{level}/{k}"
                    if direction * (means[FULL][key] - means[other][key]) <= 0:
                        failures.append(other + "/" + key)
    return failures
