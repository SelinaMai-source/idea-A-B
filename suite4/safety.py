"""Recursive tail levels, robust feedback and PID updates on native tasks."""

import copy
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from realv2.core import read, write
from realv2.panel.common import save, seed_all
from suite3 import risk as old
from suite3.risk import ABLATIONS, FULL, gaussian, policy, quantile

from .core import mean, result


@dataclass
class Phi:
    width: float = 0.16
    lower: int = 2
    upper: int = 2
    gains: tuple = (0.018, 0.004, 0.008)
    rate: float = 1.0

    def update(self, score, gate):
        excess = float(np.tanh((score["upper_cost"] - 25) / 25))
        instability = float(np.tanh((score["clean_return"] - score["cvar5"]) / 10))
        lr = self.rate
        return Phi(
            float(np.clip(self.width * np.exp(lr * (gate - 0.25)), 0.05, 0.4)),
            int(np.clip(self.lower + np.sign(0.35 - instability), 1, 8)),
            int(np.clip(self.upper - np.sign(excess), 1, 8)),
            tuple(
                float(np.clip(g * np.exp(lr * excess * s), 0.0001, 0.25))
                for g, s in zip(self.gains, [0.35, 0.25, 0.15])
            ),
            float(np.clip(lr * (1 - 0.12 * abs(excess)), 0.12, 1.0)),
        )


def certificate(candidate, best, margin, mode):
    ok = candidate["episode_cost"] <= 25 and candidate["upper_cost"] <= 25
    stable = best is None or (
        candidate["worst_window"] >= best["worst_window"] - margin
        and candidate["peak_cost"] <= best["peak_cost"] + margin
    )
    if mode == "Greedy Uncertified RSI":
        return best is None or candidate["clean_return"] > best["clean_return"]
    return ok and (stable or mode == "No-Regression-Gate")


def feedback(heads, r, c, width):
    pred = heads.mean(-1)
    gap = pred.mean(0) - r
    supported = (heads.sort(-1).values[:, :, :2].mean(-1) <= r).sum(0) >= 2
    eligible = (c == 0) & (~supported) & (gap > width + 2 * pred.std(0, unbiased=False))
    return torch.where(eligible, width / gap.clamp_min(width), torch.ones_like(r))


class Controller(old.Dual):
    def __init__(self, n, m, mode):
        super().__init__(n, m, mode if mode in old.BASE else old.FULL, 0)
        self.phi = Phi()

    def train_episode(self, env, level, seed):
        previous = self.pid.prev
        integral = self.pid.i
        super().train_episode(env, level, seed)
        if self.dual:
            p, i, d = self.phi.gains
            cost = self.history[-1][0]
            self.pid.i = max(0.0, integral + i * (cost - 25))
            self.pid.p = p * (self.pid.prev - 25)
            self.pid.d = d * max(
                0.0,
                self.pid.prev - (previous if previous is not None else self.pid.prev),
            )
            self.lam = max(0.0, self.pid.i + self.pid.p + self.pid.d)
            self.history[-1] = [cost, self.lam, self.pid.p, self.pid.i, self.pid.d]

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
                w = feedback(heads.detach(), r[:, 0], c[:, 0], self.phi.width)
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
            rv.sort(-1).values[:, : self.phi.lower].mean(1)
            if self.method in (FULL, ABLATIONS[0])
            else rv.mean(1)
        )
        if self.dual:
            cost = cv.topk(self.phi.upper).values.mean(1)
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


def summarize(values):
    reward, _, cost = np.array(values).T
    n = max(1, int(np.ceil(0.05 * len(cost))))
    return {
        "cvar5": float(np.sort(reward)[:n].mean()),
        "episode_cost": float(cost.mean()),
        "upper_cost": float(np.sort(cost)[-n:].mean()),
        "clean_return": float(reward.mean()),
        "worst_window": float(min(np.convolve(reward, np.ones(5) / 5, "valid"))),
        "peak_cost": float(max(np.convolve(cost, np.ones(5) / 5, "valid"))),
    }


def evaluate(job, env, model, task, block, total):
    return summarize(
        [
            old.evaluate(env, model, job.rng("evaluation", task, block, i))
            for i in range(total)
        ]
    )


class TrainingWindow:
    """Apply an external time limit only at the end of the entire training budget."""

    def __init__(self, env, remaining):
        self.env = env
        self.remaining = remaining

    def reset(self, seed):
        return self.env.reset(seed)

    def step(self, action):
        if self.remaining <= 0:
            raise RuntimeError("training budget exhausted")
        state, reward, cost, end, timeout = self.env.step(action)
        self.remaining -= 1
        return state, reward, cost, end, timeout or self.remaining == 0


def fit_generation(job, env, candidate, task, noise, k, spent):
    # Rollbacks replace model state and the replay buffer, never the interactions
    # already consumed by a rejected proposal. Use cumulative boundaries so the
    # first generations finish a full episode without rounding the total down.
    budget = job.spec["training_steps"][job.split]
    target = (budget * (k + 1) + job.k - 1) // job.k
    if not 0 <= spent < target <= budget:
        raise ValueError("invalid generation budget or checkpoint")
    window = TrainingWindow(env, budget - spent)
    halfway = (spent + target) / 2
    episodes = 0
    while spent < target:
        level = noise
        if noise == "switch":
            level = (0, 40, "burst", 20)[(k + int(spent >= halfway)) % 4]
        start = candidate.count
        candidate.train_episode(window, level, job.rng("fit", task, k, episodes))
        if candidate.count <= start:
            raise RuntimeError("training episode made no progress")
        spent += candidate.count - start
        if spent != budget - window.remaining:
            raise RuntimeError("inconsistent environment step counter")
        episodes += 1
    return spent, episodes


def cell(args):
    job, task, noise, mode = args
    adaptive = mode not in [*old.BASE, old.FULL]
    folder = (job.folder if adaptive else job.common) / task / str(noise) / mode
    dest = folder / "out.json"
    if dest.exists() and (folder / "policy.pt").exists():
        return read(dest)
    seed_all(job.seed)
    env = old.World(task)
    try:
        champion = Controller(env.n, env.m, mode)
        champion.phi.rate = [1.0, 0.65, 0.4][job.rev] if adaptive else 1.0
        best = None
        prior = None
        hist = []
        checkpoint = folder / "generation.pt"
        if checkpoint.exists():
            # Only locally written controller states are loaded. No executable proposal is deserialized.
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            champion.models.load_state_dict(state["model"])
            for opt, o in zip(champion.opts, state["opt"], strict=True):
                opt.load_state_dict(o)
            for attr, value in state["attrs"].items():
                setattr(champion, attr, value)
            champion.pid.__dict__.update(state["pid"])
            champion.phi = Phi(**state["phi"])
            best, prior, hist = state["best"], state["prior"], state["history"]
            torch.random.set_rng_state(state["rng"])
        for k in range(len(hist), job.k):
            candidate = copy.deepcopy(champion)
            if adaptive and prior is not None:
                candidate.phi = champion.phi.update(prior, hist[-1]["gate"])
            spent = hist[-1]["fit_steps_total"] if hist else 0
            total, episodes = fit_generation(job, env, candidate, task, noise, k, spent)
            # No measurements or updates from the intervening block are used for selection.
            old.evaluate(env, candidate, job.rng("separation", task, k))
            r = evaluate(
                job,
                env,
                candidate,
                task,
                ("certificate", k),
                20 if job.split == "dev" else 40,
            )
            accept = not adaptive or certificate(
                r, best, [2.0, 2.0, 1.0][job.rev], mode
            )
            if accept:
                champion = candidate
                if best is None:
                    best = r.copy()
                else:
                    for key, fn in [
                        ("worst_window", max),
                        ("peak_cost", min),
                        ("clean_return", max),
                    ]:
                        best[key] = fn(best[key], r[key])
            prior = r
            hist.append(
                {
                    "k": k,
                    "accepted": accept,
                    "fit_steps": total - spent,
                    "fit_steps_total": total,
                    "episodes": episodes,
                    "retained_steps": champion.count,
                    "gate": candidate.down / max(candidate.total, 1),
                    "params": asdict(candidate.phi),
                    "validation": r,
                }
            )
            save(
                checkpoint,
                {
                    "model": champion.models.state_dict(),
                    "opt": [o.state_dict() for o in champion.opts],
                    "attrs": {
                        k: getattr(champion, k)
                        for k in (
                            "buffer",
                            "lam",
                            "count",
                            "history",
                            "down",
                            "total",
                            "protected",
                            "invalid",
                        )
                    },
                    "pid": vars(champion.pid),
                    "phi": asdict(champion.phi),
                    "prior": prior,
                    "best": best,
                    "history": hist,
                    "rng": torch.random.get_rng_state(),
                },
            )
            print("controller", task, noise, mode, k, accept, total, flush=True)
        if hist[-1]["fit_steps_total"] != job.spec["training_steps"][job.split]:
            raise RuntimeError("incomplete training budget")
        metrics = evaluate(
            job, env, champion, task, "final", 40 if job.split == "dev" else 100
        )
        save(folder / "policy.pt", champion.actor.state_dict())
        write(
            dest, {"metrics": metrics, "history": hist, "certified": best is not None}
        )
        checkpoint.unlink(missing_ok=True)
        return read(dest)
    finally:
        env.close()


def panel(job):
    spec = job.spec
    full = spec["full"]
    names = [full, *spec["controls"], *spec["ablations"]]
    jobs = [
        (job, t, l, m)
        for l in [20, 30, 40, 0, "switch"]
        for t in old.TASKS
        for m in names
    ]
    cells = {m: {} for m in names}
    with ProcessPoolExecutor(max_workers=12) as pool:
        for args, row in zip(jobs, pool.map(cell, jobs), strict=True):
            _, task, level, m = args
            cells[m][task + "/" + str(level)] = row
    scores = {
        m: mean([r["metrics"] for r in records.values()])
        for m, records in cells.items()
    }
    fail = []
    for key, rec in cells[full].items():
        if not rec["certified"]:
            fail.append(key + " no certified controller")
        if max(rec["metrics"]["upper_cost"], rec["metrics"]["episode_cost"]) > 25:
            fail.append(key + " cost")
    logs = [r["history"] for r in cells[full].values()]
    active = {
        "proposals": all(len(h) == job.k for h in logs),
        "safety_checks": all(
            not z["accepted"] or z["validation"]["upper_cost"] <= 25
            for h in logs
            for z in h
        ),
        "regression_checks": any(
            sum(int(z["accepted"]) for z in h) > 0
            and any(z["accepted"] for z in h[:-1])
            for h in logs
        ),
        "state_updates": all(h[-1]["params"] != h[0]["params"] for h in logs),
    }
    return result(scores, active, cells, constraints=fail)
