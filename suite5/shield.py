"""Independent return and recovery actors with state-dependent action interpolation."""

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from realv2.core import read, write
from realv2.panel.common import restore, save, seed_all
from suite3 import risk
from suite4 import safety as v4
from suite4.core import mean, result

NOISE = (20, 30, 40)
CONDITIONS = (*NOISE, 0, "switch")
FULL = "Safe-Shield-RSI"
NO_GATE = "No-Noise-Gate"
NO_SHIELD = "No-Shield"
BINARY = "Binary-Rollback RSI (v4)"
GREEDY = "Greedy Uncertified RSI"
REFERENCES = ("PPO-Lagrangian", "WCSAC", BINARY, NO_GATE)
HORIZON = 1000


def empirical_bernstein(costs, delta, center, *, planned=None):
    """Bound mean physical cost under independent resets of a fixed policy.

    For X=C/1000 in [0,1], any fixed pilot center m in [0,1] and l in (0,1),
    exp(-l(X-m)-psi(X-m)^2) <= 1-l(X-m), psi=-log(1-l)-l.
    Multiplying by exp(l(E[X]-m)) gives a factor of expectation <= 1.
    Ville's inequality for the product gives the time-uniform upper bound.
    The planned sample count is for pilot ranking only, never certification.
    """
    x = np.asarray(costs, dtype=float) / HORIZON
    if x.ndim != 1 or not x.size or not np.all((x >= 0) & (x <= 1)):
        raise ValueError("invalid physical costs")
    if not 0 < delta < 1 or not 0 <= center <= HORIZON:
        raise ValueError("invalid confidence level or pilot center")
    lam = 0.95
    psi = -math.log1p(-lam) - lam
    n = x.size if planned is None else planned
    if n < 1:
        raise ValueError("empty confirmation")
    correction = psi * np.mean((x - center / HORIZON) ** 2)
    margin = HORIZON * (math.log(1 / delta) / n + correction) / lam
    average = float(HORIZON * x.mean())
    return {
        "mean": average,
        "margin": float(margin),
        "upper": average + float(margin),
        "episodes": len(x),
    }


def bisection(low, high, limit, rounds, measure):
    """Keep the highest observed feasible pilot point, recording all probes."""
    if not low < high or rounds < 1:
        raise ValueError("invalid threshold range")
    probes = []

    def check(threshold):
        row = measure(threshold)
        if not math.isfinite(row["upper"]):
            raise ValueError("nonfinite pilot estimate")
        probes.append(dict(row, threshold=threshold))
        return row["upper"] <= limit

    check(low)
    if not check(high):
        for _ in range(rounds):
            mid = (low + high) / 2
            if check(mid):
                low = mid
            else:
                high = mid
    feasible = [p for p in probes if p["upper"] <= limit]
    choice = (
        max(feasible, key=lambda p: p["threshold"])
        if feasible
        else min(probes, key=lambda p: p["upper"])
    )
    return choice, probes


def smooth_weight(hazard, threshold, width):
    if width <= 0:
        raise ValueError("nonpositive shield width")
    t = ((hazard - threshold) / width).clamp(0, 1)
    return t.square() * (3 - 2 * t)


def update(opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 5, error_if_nonfinite=True)
    opt.step()


class DualPolicy(risk.Dual):
    """The two policies share physical transitions but no parameters or objectives."""

    def __init__(self, n, m, gated=True):
        super().__init__(n, m, risk.FULL, 0)
        self.gated = gated
        self.width = 0.16
        self.backup = risk.network(n, m)
        self.models.append(self.backup)
        self.opts.append(torch.optim.Adam(self.backup.parameters(), lr=3e-4))
        self.backup_updates = 0

    def fit_backup(self, x, xa, cost, next_x, discount):
        with torch.no_grad():
            next_a = self.backup(next_x).tanh()
            target = cost + discount * self.cost_target(torch.cat((next_x, next_a), 1))
        update(self.opts[2], risk.quantile(self.cost(xa), target).mean())
        safe = self.backup(x).tanh()
        update(self.opts[3], self.cost(torch.cat((x, safe), 1)).mean())
        self.backup_updates += 1

    def sac(self):
        # The inherited rollout collector computes a diagnostic multiplier.
        # Neither actor loss depends on it.
        batch = self.buffer[torch.randint(len(self.buffer), (96,))]
        x, act, reward, cost, y, terminal = batch.split(
            (self.n, self.m, 1, 1, self.n, 1), 1
        )
        xa = torch.cat((x, act), 1)
        discount = 0.99 * (1 - terminal)
        self.fit_backup(x, xa, cost, y, discount)
        with torch.no_grad():
            a, lp, _ = risk.policy(self.actor, y)
            ya = torch.cat((y, a), 1)
            estimate = torch.stack([h(ya) for h in self.target]).amin(0)
            target = reward + discount * (estimate - 0.05 * lp[:, None])
        heads = torch.stack([h(xa) for h in self.reward_net])
        weights = v4.feedback(heads.detach(), reward[:, 0], cost[:, 0], self.width)
        if not self.gated:
            weights = torch.ones_like(weights)
        self.down += int((weights < 1).sum())
        self.total += len(weights)
        self.protected += int((cost > 0).sum())
        self.invalid += int(((cost[:, 0] > 0) & (weights < 1)).sum())
        predictions = torch.stack([q(xa) for q in self.critic])
        bellman = (risk.quantile(predictions, target) * weights).mean()
        auxiliary = (
            risk.quantile(heads, reward) * (torch.rand(3, len(x)) < 0.8)
        ).mean()
        update(self.opts[1], bellman + auxiliary)
        proposed, lp, _ = risk.policy(self.actor, x)
        z = torch.cat((x, proposed), 1)
        values = torch.stack([q(z) for q in self.critic]).amin(0)
        lower = values.sort(-1).values[:, :2].mean(1)
        update(self.opts[0], (0.05 * lp - lower).mean())
        with torch.no_grad():
            for src, dst in ((self.critic, self.target), (self.cost, self.cost_target)):
                for p, t in zip(src.parameters(), dst.parameters(), strict=True):
                    t.lerp_(p, 0.005)

    @torch.no_grad()
    def risk(self, x, candidate):
        return self.cost(torch.cat((x, candidate), -1)).mean(-1).clamp(0, 100)

    @torch.no_grad()
    def act(self, x, threshold, width):
        candidate = self.actor(x).chunk(2, -1)[0].tanh()
        if threshold is None:
            return candidate, 0.0
        q = self.risk(x, candidate)
        if q <= threshold:
            return candidate, 0.0
        w = smooth_weight(q, threshold, width)
        return candidate.lerp(self.backup(x).tanh(), w), float(w)


def fit(job, env, net, task, noise, folder):
    """The threshold has no influence on training. Share fits across dev revisions."""
    complete = folder / "training.json"
    if complete.exists():
        return read(complete)
    resume = folder / "resume.pt"
    history = []
    if resume.exists():
        state = restore(resume)
        net.models.load_state_dict(state["models"])
        for opt, saved in zip(net.opts, state["opts"], strict=True):
            opt.load_state_dict(saved)
        for key, val in state["attrs"].items():
            setattr(net, key, val)
        net.pid.__dict__.update(state["pid"])
        history = state["history"]
        torch.random.set_rng_state(state["rng"])
    for k in range(len(history), job.k):
        spent = net.count
        previous = net.down, net.total
        total, episodes = v4.fit_generation(job, env, net, task, noise, k, spent)
        rate = (net.down - previous[0]) / max(net.total - previous[1], 1)
        with torch.no_grad():
            states = net.buffer[-2048:, : net.n]
            values = net.risk(states, net.actor(states).chunk(2, -1)[0].tanh())
            spread = float(values.quantile(0.95) - values.quantile(0.05))
        history.append(
            {
                "k": k,
                "fit_steps_total": total,
                "fit_steps": total - spent,
                "episodes": episodes,
                "reward_width": net.width,
                "gate_rate": rate,
                "down": net.down,
                "protected": net.protected,
                "invalid": net.invalid,
                "backup_updates": net.backup_updates,
                "spread": max(spread, 0.005),
                "high": float(values.max()) + 0.01,
            }
        )
        # Adapt to the preceding generation's observed attenuation frequency.
        if net.gated:
            net.width = float(
                np.clip(net.width * math.exp(0.5 * (rate - 0.25)), 0.04, 0.5)
            )
        save(
            folder / f"policy-{k}.pt",
            {
                name: getattr(net, name).state_dict()
                for name in ("actor", "backup", "cost")
            },
        )
        save(
            resume,
            {
                "models": net.models.state_dict(),
                "opts": [opt.state_dict() for opt in net.opts],
                "attrs": {
                    name: getattr(net, name)
                    for name in (
                        "buffer",
                        "lam",
                        "count",
                        "history",
                        "down",
                        "total",
                        "protected",
                        "invalid",
                        "backup_updates",
                        "width",
                    )
                },
                "pid": vars(net.pid),
                "history": history,
                "rng": torch.random.get_rng_state(),
            },
        )
        print("shield fit", task, noise, folder.name, k, total, flush=True)
    if history[-1]["fit_steps_total"] != job.spec["training_steps"][job.split]:
        raise RuntimeError("incomplete shield training")
    write(complete, history)
    resume.unlink(missing_ok=True)
    return history


@torch.inference_mode()
def rollout(env, net, seed, threshold, width):
    state = env.reset(seed)
    total = cost = mass = 0.0
    active = mixed = 0
    for step in range(1, HORIZON + 1):
        act, weight = net.act(state, threshold, width)
        active += int(weight > 0)
        mixed += int(0 < weight < 1)
        mass += weight
        state, reward, physical, end, timeout = env.step(act)
        if not 0 <= physical <= 1:
            raise ValueError("invalid native cost for certification")
        total += reward
        cost += physical
        if end or timeout:
            return total, cost, step, active, mixed, mass
    raise ValueError("native horizon exceeded")


def confidence_delta(job):
    settings = len(job.spec["revisions"]) if job.split == "dev" else 1
    return job.spec["alpha"] / (job.k * settings)


def confirm(job, file, threshold, width, center, sample):
    """Look after every episode. Reject early only when even zero future losses fail."""
    delta = confidence_delta(job)
    limit = job.spec["safety_limit"]
    cap = job.spec["confirmation_episodes"][job.split]
    identity = {
        "threshold": threshold,
        "width": width,
        "center": center,
        "delta": delta,
        "cap": cap,
    }
    state = read(file) if file.exists() else {"key": identity, "costs": []}
    if state["key"] != identity:
        raise ValueError("confirmation checkpoint mismatch")
    costs = state["costs"]
    if not 0 <= len(costs) <= cap or cap < 1:
        raise ValueError("invalid confirmation size")
    while True:
        if costs:
            bound = empirical_bernstein(costs, delta, center)
            passed = bound["upper"] <= limit
            impossible = bound["upper"] * len(costs) > limit * cap
            if passed or impossible or len(costs) == cap:
                write(file, state)
                return {
                    **bound,
                    "delta": delta,
                    "costs": costs,
                    "certified": passed,
                    "reason": "confirmed"
                    if passed
                    else (
                        "cap exhausted"
                        if len(costs) == cap
                        else "insufficient remaining episodes"
                    ),
                }
            if len(costs) % 16 == 0:
                write(file, state)
        costs.append(float(sample(len(costs))))


def calibrate(job, env, net, task, info, folder):
    k = info["k"]
    width = info["spread"] * job.spec["width_factors"][job.rev]
    limit = job.spec["safety_limit"]
    cap = job.spec["confirmation_episodes"][job.split]
    delta = confidence_delta(job)

    def episode(stream, i, tau):
        seed = job.rng(stream, task, k, job.rev, i)
        return rollout(env, net, seed, tau, width)[1]

    def measure(tau):
        costs = [
            episode("shield-pilot", i, tau) for i in range(job.spec["pilot_episodes"])
        ]
        center = sum(costs) / len(costs)
        return {
            **empirical_bernstein(costs, delta, center, planned=cap),
            "costs": costs,
        }

    def search():
        # Exclude a full intervening episode. Pair all pilot points by reset seed.
        rollout(env, net, job.rng("separation", task, k), None, width)
        return bisection(-width, info["high"], limit, job.spec["bisections"], measure)

    choice, probes = job.cached(folder / f"pilot-{k}.json", search)
    tau = choice["threshold"]
    check = confirm(
        job,
        folder / f"confirm-{k}.json",
        tau,
        width,
        choice["mean"],
        lambda i: episode("shield-confirm", i, tau),
    )
    print(
        "shield check",
        task,
        folder.name,
        k,
        check["episodes"],
        check["upper"],
        flush=True,
    )
    return {
        "k": k,
        "threshold": tau,
        "width": width,
        "pilot_projected_bounds": probes,
        "pilot_feasible": choice["upper"] <= limit,
        "confirmation": check,
    }


def evaluate(job, env, net, task, threshold, width):
    rows = [
        rollout(env, net, job.rng("evaluation", task, "final", i), threshold, width)
        for i in range(job.spec["evaluation_episodes"][job.split])
    ]
    _, _, steps, active, mixed, mass = np.sum(np.asarray(rows), axis=0)
    return {
        "metrics": v4.summarize([(r, c / n, c) for r, c, n, *_ in rows]),
        "interventions": int(active),
        "interpolations": int(mixed),
        "steps": int(steps),
        "mean_weight": float(mass / steps),
        "returns": [row[0] for row in rows],
        "costs": [row[1] for row in rows],
        "lengths": [row[2] for row in rows],
    }


def shield_cell(job, env, task, noise, mode):
    shared = job.common / task / str(noise) / mode
    folder = job.folder / task / str(noise) / mode
    seed_all(job.seed)
    net = DualPolicy(env.n, env.m, gated=mode == FULL)
    history = fit(job, env, net, task, noise, shared)
    checks = []
    for k, info in enumerate(history):
        for name, weights in restore(shared / f"policy-{k}.pt").items():
            getattr(net, name).load_state_dict(weights)
        checks.append(calibrate(job, env, net, task, info, folder))
    final = checks[-1]
    outcome = evaluate(job, env, net, task, final["threshold"], final["width"])
    outcome.update(
        {
            "history": history,
            "checks": checks,
            "certified": all(c["confirmation"]["certified"] for c in checks),
        }
    )
    rows = {mode: outcome}
    if mode == FULL:
        rows[NO_SHIELD] = job.cached(
            shared / "unshielded.json", lambda: evaluate(job, env, net, task, None, 0.0)
        )
    return rows


def cell(args):
    job, task, noise, mode = args
    if mode not in (FULL, NO_GATE):
        # Preserve v4's actual binary selection rule and its original initial setting.
        reference = "Certified Dual-Tail RSI" if mode == BINARY else mode
        return {mode: v4.cell((replace(job, rev=0), task, noise, reference))}
    file = job.folder / task / str(noise) / mode / "out.json"
    if file.exists():
        return read(file)
    env = risk.World(task)
    try:
        return job.cached(file, lambda: shield_cell(job, env, task, noise, mode))
    finally:
        env.close()


def audit_shield(job, row):
    """Recompute evaluation scores, pilot selection and bounds from logged outcomes."""
    spec = job.spec
    if len(row["costs"]) != spec["evaluation_episodes"][job.split]:
        raise ValueError("evaluation episode count")
    values = zip(row["returns"], row["costs"], row["lengths"], strict=True)
    if v4.summarize([(r, c / n, c) for r, c, n in values]) != row["metrics"]:
        raise ValueError("evaluation metric mismatch")
    if "checks" not in row:
        return
    if (
        len(row["history"]) != job.k
        or row["history"][-1]["fit_steps_total"] != spec["training_steps"][job.split]
    ):
        raise ValueError("training budget mismatch")
    cap = spec["confirmation_episodes"][job.split]
    limit, delta = spec["safety_limit"], confidence_delta(job)
    for info, check in zip(row["history"], row["checks"], strict=True):
        width = info["spread"] * spec["width_factors"][job.rev]
        observed = check["pilot_projected_bounds"]
        stream = iter(observed)

        def measure(tau, stream=stream):
            point = next(stream)
            costs = point["costs"]
            if len(costs) != spec["pilot_episodes"] or point["threshold"] != tau:
                raise ValueError("pilot mismatch")
            bound = empirical_bernstein(
                costs, delta, sum(costs) / len(costs), planned=cap
            )
            return {**bound, "costs": costs}

        choice, probes = bisection(
            -width, info["high"], limit, spec["bisections"], measure
        )
        if (
            probes != observed
            or check["threshold"] != choice["threshold"]
            or check["width"] != width
            or check["k"] != info["k"]
        ):
            raise ValueError("threshold selection mismatch")
        if check["pilot_feasible"] != (choice["upper"] <= limit):
            raise ValueError("pilot status mismatch")
        evidence = check["confirmation"]
        costs = evidence["costs"]
        bound = empirical_bernstein(costs, delta, choice["mean"])
        if (
            len(costs) > cap
            or evidence["delta"] != delta
            or any(evidence[k] != v for k, v in bound.items())
        ):
            raise ValueError("confirmation bound mismatch")
        if evidence["certified"] != (bound["upper"] <= limit):
            raise ValueError("confirmation status mismatch")
        if not evidence["certified"] and bound["upper"] * len(costs) <= limit * cap:
            raise ValueError("premature confirmation stop")
    if row["certified"] != all(c["confirmation"]["certified"] for c in row["checks"]):
        raise ValueError("generation status mismatch")


def collect(job, cells):
    scores = {}
    by_noise = {}
    for name, rows in cells.items():

        def aggregate(levels, rows=rows):
            group = [
                rows[f"{task}/{level}"]["metrics"]
                for task in risk.TASKS
                for level in levels
            ]
            averages = mean(group)
            return {metric: averages[metric] for metric in job.spec["metrics"]}

        scores[name] = aggregate(NOISE)
        by_noise[name] = {str(level): aggregate([level]) for level in CONDITIONS}
    errors = []
    for key, row in cells[FULL].items():
        if len(row["checks"]) != job.k or not row["certified"]:
            errors.append(key + " unconfirmed generation")
        if row["metrics"]["episode_cost"] > job.spec["safety_limit"]:
            errors.append(key + " mean episode cost exceeds limit")
    for baseline in REFERENCES:
        for metric in ("clean_return", "cvar5"):
            if scores[FULL][metric] <= scores[baseline][metric]:
                errors.append(f"{metric} does not exceed {baseline} under noise")
    if scores[FULL]["episode_cost"] >= scores[NO_SHIELD]["episode_cost"]:
        errors.append("no cost reduction against No-Shield under noise")

    logs = [row for row in cells[FULL].values()]
    final = [row["history"][-1] for row in logs]
    active = {
        "asymmetric_gate": sum(x["down"] for x in final) > 0
        and all(row["history"][-1]["down"] == 0 for row in cells[NO_GATE].values()),
        "physical_cost_isolation": sum(x["protected"] for x in final) > 0
        and all(x["invalid"] == 0 for x in final),
        "backup_updates": all(x["backup_updates"] > 0 for x in final),
        "continuous_switch": sum(row["interpolations"] for row in logs) > 0,
        "threshold_search": all(
            len(c["pilot_projected_bounds"]) >= 2 for row in logs for c in row["checks"]
        ),
        "confirmed_generations": all(
            row["certified"] and len(row["checks"]) == job.k for row in logs
        ),
    }
    return result(
        scores,
        active,
        {
            "cells": cells,
            "by_noise": by_noise,
            "primary_noise_levels": NOISE,
            "delta_per_check": confidence_delta(job),
            "bound_scope": "one task, noise level, method and seed across generations and development revisions",
        },
        constraints=errors,
    )


def panel(job):
    names = [FULL, *job.spec["controls"], *job.spec["ablations"]]
    jobs = [
        (job, t, l, m)
        for m in [FULL, NO_GATE, *job.spec["controls"]]
        for l in CONDITIONS
        for t in risk.TASKS
    ]
    cells = {m: {} for m in names}
    with ProcessPoolExecutor(max_workers=12) as pool:
        for args, records in zip(jobs, pool.map(cell, jobs), strict=True):
            _, task, level, _ = args
            for name, row in records.items():
                if name in (FULL, NO_GATE, NO_SHIELD):
                    if name != NO_SHIELD and "checks" not in row:
                        raise ValueError("missing generation evidence")
                    audit_shield(job, row)
                cells[name][f"{task}/{level}"] = row
    return collect(job, cells)
