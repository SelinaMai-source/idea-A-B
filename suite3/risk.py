"""Independent reward and cost distributional networks in native Safety-Gymnasium."""

import copy, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from realv2.core import digest, read, write
from realv2.panel.risk import (
    World,
    TASKS,
    policy,
    network,
    quantile,
    evaluate,
    Learner,
    NQ,
)
from realv2.panel.common import restore, save, seed_all, average
from .base import allow, DEV

STAGE = "03"
FULL = "NG-CVaR-SI-v3"
ABLATIONS = ["CVaR-no-Gate", "Mean-Reward-Lag"]
BASE = ["PPO-Lagrangian", "SAC-Lagrangian", "WCSAC"]
METHODS = [FULL, *BASE, *ABLATIONS]
METRICS = {"cvar5": 1, "clean_return": 1, "episode_cost": -1}
PRIMARY = "cvar5"
LEVELS = (20, 30, 40, 0, "burst")
LIMIT = 25.0
ROUNDS = [
    "Independent upper cost tail, reward-only consistency gate and PID with unit gain.",
    "Increase proportional and integral response to persistent cost overshoot. Keep the gate fixed.",
    "Damp transients with a smoothed derivative and a stricter negative residual cutoff to preserve more clean reward.",
]
PROTOCOL = """Safety-Gymnasium 1.0.0 uses native MuJoCo transitions and clean returns on SafetyPointGoal1-v0, SafetyCarGoal1-v0 and SafetyPointButton1-v0. Dev trains for 20,000 interactions per cell and evaluates 40 complete greedy episodes. Test trains for 100,000 and evaluates 100. Common reset seeds are disjoint across splits. The lower 5% of episode returns defines cvar5. Only training rewards receive independent unit losses at 0, 20, 30 and 40 percent. Stress uses persistent Pareto bursts. Main comparisons equally weight the nine noisy cells. Clean and burst conditions are reported separately.

The independent physical critic uses upper 5% discounted cost quantiles without reward masks. The reward ensemble uses lower 5% quantiles. Physical cost events bypass the asymmetric feedback gate. A nonnegative PID multiplier uses complete undiscounted episode costs against 25. Each noisy cell must meet this limit, match or improve on PPO and WCSAC costs and exceed their returns and both ablations on both return metrics. The three SAC comparators use matched action models. WCSAC is a Gaussian Wasserstein implementation with a closed-form normal upper CVaR and an episodic multiplier. SAC-Lagrangian uses scalar critics. The two leave-one-out variants share the PID setting of their round. All Pareto points are observed policies at the same budget.

Method references include [PID Lagrangian](https://proceedings.mlr.press/v119/stooke20a.html) and [WCSAC](https://cdn.aaai.org/ojs/17272/17272-13-20766-1-2-20210518.pdf)."""


class PID:
    def __init__(self, rev):
        self.rev = rev
        self.i = 0.1
        self.prev = None
        self.p = self.d = 0.0

    def update(self, c):
        kp, ki, kd, decay = [
            (0.018, 0.004, 0.008, 0.6),
            (0.04, 0.009, 0.012, 0.6),
            (0.03, 0.007, 0.015, 0.85),
        ][self.rev]
        self.i = max(0.0, self.i + ki * (c - LIMIT))
        smooth = c if self.prev is None else decay * self.prev + (1 - decay) * c
        self.p = kp * (smooth - LIMIT)
        self.d = kd * max(
            0.0, smooth - (self.prev if self.prev is not None else smooth)
        )
        self.prev = smooth
        return max(0.0, self.i + self.p + self.d)


def gate_weight(heads, r, c, rev):
    # An immediate-reward prediction avoids comparing a Bellman value to one-step noise.
    means = heads.mean(-1)
    spread = means.std(0, unbiased=False)
    gap = means.mean(0) - r
    supported = (heads.sort(-1).values[:, :, :2].mean(-1) <= r).sum(0) >= 2
    width = (0.16, 0.16, 0.27)[rev]
    eligible = (c == 0) & (~supported) & (gap > width + 2 * spread)
    return torch.where(eligible, width / gap.clamp_min(width), torch.ones_like(r))


def gaussian(mean, raw):
    sigma = F.softplus(raw) + 1e-4
    return mean + 2.0627128075 * sigma


class Dual(Learner):
    def __init__(self, n, m, method, rev):
        self.n, self.m, self.method, self.rev = n, m, method, rev
        self.ppo = method == BASE[0]
        self.dual = method in [FULL, *ABLATIONS]
        self.gated = method in [FULL, ABLATIONS[1]]
        self.wc = method == "WCSAC"
        self.pid = PID(rev)
        self.actor = network(n, 2 * m)
        self.critic = (
            network(n, 2)
            if self.ppo
            else nn.ModuleList(
                [network(n + m, NQ if self.dual else 1) for _ in range(2)]
            )
        )
        self.cost = network(n + m, NQ if self.dual else (2 if self.wc else 1))
        self.reward_net = (
            nn.ModuleList([network(n + m, NQ) for _ in range(3)])
            if self.dual
            else nn.ModuleList()
        )
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.cost_target = copy.deepcopy(self.cost).requires_grad_(False)
        self.models = nn.ModuleList(
            [
                self.actor,
                self.critic,
                self.cost,
                self.reward_net,
                self.target,
                self.cost_target,
            ]
        )
        self.opts = [
            torch.optim.Adam(self.actor.parameters(), lr=3e-4),
            torch.optim.Adam(
                [*self.critic.parameters(), *self.reward_net.parameters()], lr=3e-4
            ),
            torch.optim.Adam(self.cost.parameters(), lr=3e-4),
        ]
        self.lam = 0.1
        self.count = self.down = self.total = self.protected = self.invalid = 0
        self.buffer = torch.empty(0, 2 * n + m + 3)
        self.history = []

    def sac(self):
        x, a, r, c, y, d = self.buffer[torch.randint(len(self.buffer), (96,))].split(
            (self.n, self.m, 1, 1, self.n, 1), 1
        )
        xa = torch.cat((x, a), 1)
        qr = torch.stack([h(xa) for h in self.critic])
        qc = self.cost(xa)
        with torch.no_grad():
            act, lp, _ = policy(self.actor, y)
            ya = torch.cat((y, act), 1)
            disc = 0.99 * (1 - d)
            tr = r + disc * (
                torch.stack([h(ya) for h in self.target]).amin(0) - 0.05 * lp[:, None]
            )
            next_cost = self.cost_target(ya)
            tc = c + disc * next_cost
        if self.dual:
            closs = quantile(qc, tc).mean()
            w = 1.0
            aux = 0.0
            if self.dual:
                heads = torch.stack([h(xa) for h in self.reward_net])
                w = gate_weight(heads.detach(), r[:, 0], c[:, 0], self.rev)
                if not self.gated:
                    w = torch.ones_like(w)
                self.down += int((w < 1).sum())
                self.total += len(w)
                self.protected += int((c > 0).sum())
                self.invalid += int(((w < 1) & (c[:, 0] > 0)).sum())
                aux = (quantile(heads, r) * (torch.rand(3, len(x)) < 0.8)).mean()
            rloss = (quantile(qr, tr) * w).mean() + aux
        else:
            rloss = (qr - tr).square().mean()
            if self.wc:
                # Gaussian W2 transport to the next state distribution translated by the one-step cost.
                mu, raw = qc.chunk(2, -1)
                std_target = (
                    (
                        tc[:, :1].square()
                        - mu.detach().square()
                        + disc.square() * (F.softplus(next_cost[:, 1:]) + 1e-4).square()
                    )
                    .clamp_min(1e-8)
                    .sqrt()
                )
                closs = F.mse_loss(mu, tc[:, :1]) + F.mse_loss(
                    F.softplus(raw) + 1e-4, std_target
                )
            else:
                closs = F.mse_loss(qc, tc)
        for opt, loss in zip(self.opts[1:], (rloss, closs), strict=True):
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                opt.param_groups[0]["params"], 5, error_if_nonfinite=True
            )
            opt.step()
        action, lp, _ = policy(self.actor, x)
        z = torch.cat((x, action), 1)
        rv = torch.stack([h(z) for h in self.critic]).amin(0)
        cv = self.cost(z)
        reward = (
            rv.sort(-1).values[:, :2].mean(1)
            if self.method in (FULL, ABLATIONS[0])
            else rv.mean(1)
        )
        if self.dual:
            cost = cv.topk(2).values.mean(1)
        elif self.wc:
            cost = gaussian(*cv.unbind(1))
        else:
            cost = cv[:, 0]
        self.opts[0].zero_grad()
        loss = (0.05 * lp - reward + self.lam * cost).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 5, error_if_nonfinite=True)
        self.opts[0].step()
        with torch.no_grad():
            for src, dst in ((self.critic, self.target), (self.cost, self.cost_target)):
                for p, t in zip(src.parameters(), dst.parameters(), strict=True):
                    t.lerp_(p, 0.005)

    def train_episode(self, env, level, seed):
        x = env.reset(seed)
        gen = np.random.default_rng(seed)
        burst = False
        batch = []
        while True:
            with torch.no_grad():
                a, lp, raw = policy(self.actor, x)
            y, r, c, end, timeout = env.step(a)
            if level == "burst":
                burst = gen.random() < (0.86 if burst else 0.06)
                noise = (1 + gen.pareto(2.5)) if burst else 0.0
            else:
                noise = float(gen.random() < level / 100)
            batch.append(
                (
                    x,
                    a,
                    torch.tensor(r - noise),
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
            rows = torch.stack([torch.cat([v.flatten() for v in b[:6]]) for b in batch])
            self.buffer = torch.cat((self.buffer, rows))[-50000:]
            for _ in range((len(batch) + 3) // 4):
                self.sac()
        cost = sum(float(b[3]) for b in batch)
        self.lam = (
            self.pid.update(cost)
            if self.dual
            else max(0.0, self.lam + 0.01 * (cost - LIMIT))
        )
        self.history.append([cost, self.lam, self.pid.p, self.pid.i, self.pid.d])


def cell(args):
    root, phase, seed, rev, task, level, method = args
    suffix = f"r{rev}" if method not in BASE else "shared"
    folder = root / phase / str(seed) / task / str(level) / suffix / method
    output = folder / "scores.json"
    if output.exists():
        return read(output)
    seed_all(seed)
    env = World(task)
    try:
        net = Dual(env.n, env.m, method, rev)
        ck = folder / "state.pt"
        if ck.exists():
            state = restore(ck)
            net.models.load_state_dict(state["models"])
            for opt, x in zip(net.opts, state["opts"], strict=True):
                opt.load_state_dict(x)
            net.__dict__.update(state["attrs"])
            net.pid.__dict__.update(state["pid"])
            torch.random.set_rng_state(state["rng"])
        steps, episodes = (20000, 40) if phase == "dev" else (100000, 100)

        def reset_id(label, i):
            return int(digest(f"{phase}/{seed}/{task}/{label}/{i}")[:8], 16)

        while net.count < steps:
            net.train_episode(env, level, reset_id("train", len(net.history)))
            if len(net.history) % 4 == 0 or net.count >= steps:
                save(
                    ck,
                    dict(
                        models=net.models.state_dict(),
                        opts=[o.state_dict() for o in net.opts],
                        pid=vars(net.pid),
                        attrs={
                            k: getattr(net, k)
                            for k in (
                                "count",
                                "buffer",
                                "lam",
                                "down",
                                "total",
                                "protected",
                                "invalid",
                                "history",
                            )
                        },
                        rng=torch.random.get_rng_state(),
                    ),
                )
                print(phase, seed, rev, task, level, method, net.count, flush=True)
        path = folder / "eval.json"
        values = read(path) if path.exists() else []
        while len(values) < episodes:
            values.append(evaluate(env, net, reset_id("eval", len(values))))
            write(path, values)
        score, _, cost = np.array(values).T
        row = dict(
            clean_return=float(score.mean()),
            episode_cost=float(cost.mean()),
            cvar5=float(np.sort(score)[: episodes // 20].mean()),
            gate_rate=net.down / max(1, net.total),
            protected=net.protected,
            masked_harm=net.invalid,
            pid_active=int(
                all(any(abs(v[j]) > 1e-8 for v in net.history) for j in (2, 3, 4))
            ),
            mean_lambda=float(np.mean(net.history, axis=0)[1]),
        )
        save(folder / "actor.pt", net.actor.state_dict())
        write(folder / "pid.json", net.history)
        write(output, row)
        ck.unlink(missing_ok=True)
        print("complete", phase, seed, rev, task, level, method, row, flush=True)
        return row
    finally:
        env.close()


def panel(root, seed, rev):
    phase = allow(root, seed, rev)
    jobs = [
        (root, phase, seed, rev, t, l, m)
        for l in LEVELS
        for m in METHODS
        for t in TASKS
    ]
    data = {m: {} for m in METHODS}
    with ProcessPoolExecutor(
        max_workers=int(os.environ.get("RISK_WORKERS", "14"))
    ) as pool:
        for job, row in zip(jobs, pool.map(cell, jobs), strict=True):
            *_, task, level, m = job
            data[m][f"{task}/{level}"] = row
    return dict(
        scores={
            m: average(v for k, v in d.items() if k.split("/")[1] in ["20", "30", "40"])
            for m, d in data.items()
        },
        cells=data,
        stress={
            m: average(v for k, v in d.items() if k.endswith("/burst"))
            for m, d in data.items()
        },
    )


def fail(panel):
    d = panel["cells"]
    checks = []
    for k, row in d[FULL].items():
        if k.split("/")[1] not in ["20", "30", "40"]:
            continue
        if row["episode_cost"] > LIMIT:
            checks.append(k + "/budget")
        if (
            row["masked_harm"]
            or not row["pid_active"]
            or not row["gate_rate"]
            or not row["protected"]
        ):
            checks.append(k + "/mechanism")
        for m in [BASE[0], BASE[2], *ABLATIONS]:
            for metric in ("cvar5", "clean_return"):
                if row[metric] <= d[m][k][metric]:
                    checks.append(f"{k}/{m}/{metric}")
            if m in BASE and row["episode_cost"] > d[m][k]["episode_cost"]:
                checks.append(f"{k}/{m}/episode_cost")
    return checks
