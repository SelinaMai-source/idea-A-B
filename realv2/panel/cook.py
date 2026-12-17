"""Full 400-step Overcooked episodes. BC from observed human actions. The barrier
uses loss of partner ingredient and dish work per 100 steps between episode
halves. Report sparse environment reward and signed drift separately. Compact
population and opponent-shaping reimplementations use the same network."""

import ast
import copy
import json
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState
from torch import nn

from realv2.core import LAB

from .common import average, restore, save, seed_all

LAYOUTS = (
    "cramped_room",
    "asymmetric_advantages",
    "coordination_ring",
    "counter_circuit",
    "forced_coordination",
)
HUMANS = ("pg", "dqn", "slack")
FULL = "BASC-v2"
BASELINES = ("FCP", "MEP", "COLE", "LOLA-DiCE") + tuple(
    m + "-Lag" for m in ("FCP", "MEP", "COLE", "LOLA-DiCE")
)
OPTIONAL = ("Inertia", "Implicit", "Barrier")
METRICS = {"reward": 1, "drift": -1, "soups": 1, "reward_fast": 1, "reward_slow": 1}
METRICS.update(
    {f"{name}/{k}": d for name in LAYOUTS for k, d in (("reward", 1), ("drift", -1))}
)
LOGS = LAB / "src/overcooked/src/human_aware_rl/static/human_data/cleaned"


@lru_cache(2)
def logs(year, split="train"):
    return pd.read_pickle(LOGS / f"{year}_hh_trials_{split}.pickle")


def actions(text):
    return [
        Action.ACTION_TO_INDEX[a.lower() if isinstance(a, str) else tuple(a)]
        for a in ast.literal_eval(text)
    ]


def encode(mdp, state):
    return np.asarray(
        mdp.lossless_state_encoding(state, horizon=400), dtype=np.float32
    ).reshape(2, -1)


def examples(mdp, name):
    path = LAB / "runs/04" / f"{name}-official-pairs-v1.pt"
    if not path.exists():
        frame = logs(2020 if name == "counter_circuit" else 2019)
        label = "random0" if name == "forced_coordination" else name
        x, y = [], []
        for row in frame[frame.layout_name == label].itertuples():
            s = OvercookedState.from_dict(json.loads(row.state))
            x.append(encode(mdp, s))
            y.append(actions(row.joint_action))
        if len(x) < 100 or set(np.array(y).ravel()) != set(range(6)):
            raise ValueError("incomplete human log")
        save(path, (torch.from_numpy(np.vstack(x)), torch.tensor(y).flatten()))
    return restore(path)


def net(n):
    return nn.Sequential(
        nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 6)
    )


def clone(job, mdp, name):
    x, y = examples(mdp, name)
    model = net(x.size(1))
    path = job.base / job.key / f"bc-{job.seed}-{name}.pt"
    if not path.exists():
        seed_all(job.seed)
        model = net(x.size(1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        weight = (len(y) / y.bincount().float()).sqrt()
        for _ in range(18):
            for idx in torch.randperm(len(x)).split(256):
                loss = F.cross_entropy(model(x[idx]), y[idx], weight=weight)
                opt.zero_grad()
                loss.backward()
                opt.step()
        save(path, model.state_dict())
    model.load_state_dict(restore(path))
    return model


def discount(values, gamma=0.98):
    result = torch.empty_like(values)
    carry = 0.0
    for i in reversed(range(len(values))):
        carry = values[i] + gamma * carry
        result[i] = carry
    return result


def logprob(net, x, a):
    return net(x).log_softmax(-1).gather(1, a[:, None]).squeeze(1)


def norm(v):
    return (v - v.mean()) / (v.std(unbiased=False) + 1e-5)


def update(policy, loss, lr):
    opt = torch.optim.SGD(policy.parameters(), lr=lr)
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 2.0, error_if_nonfinite=True)
    opt.step()


def adapt(human, anchor, kind, rho, x, a, reward, own, robot, next_x, done):
    with torch.no_grad():
        p0 = anchor(x).softmax(-1)
    logits = human(x)
    if kind == "dqn":
        with torch.no_grad():
            tail = torch.cat([x[1:], next_x[None]])
            q = human(tail).max(-1).values
            if done:
                q[-1] = 0.0
            target = reward + 0.96 * q
        loss = F.smooth_l1_loss(logits.gather(1, a[:, None]).flatten(), target)
    else:
        if kind == "slack":
            # Work becomes costly only when the robot has already taken over.
            reward = reward - 0.8 * own * (robot.cumsum(0) > own.cumsum(0)).float()
        loss = -(
            norm(discount(reward))
            * logits.log_softmax(-1).gather(1, a[:, None]).flatten()
        ).mean()
    loss = loss + 0.1 * F.kl_div(logits.log_softmax(-1), p0, reduction="batchmean")
    update(human, loss, 0.02 * rho)


def episode(mdp, robot, partner, seed, kind=None, rho=0.0, seat=0):
    seed_all(seed)
    env = OvercookedEnv.from_mdp(mdp, horizon=400, info_level=0)
    human = copy.deepcopy(partner)
    obs, act, rs, shaped, work = [], [], [], [], []
    roles = [seat, 1 - seat]
    for t in range(400):
        x = torch.from_numpy(encode(mdp, env.state)[roles])
        with torch.no_grad():
            logits = torch.stack([robot(x[0]), human(x[1])])
            a = torch.multinomial(logits.softmax(1), 1).flatten()
        _, r, done, info = env.step(
            tuple(Action.ALL_ACTIONS[int(a[idx])] for idx in roles)
        )
        obs.append(x)
        act.append(a)
        rs.append(float(r))
        shaped.append(sum(info["shaped_r_by_agent"]))
        work.append(
            [
                sum(
                    bool(env.game_stats[k][i]) and env.game_stats[k][i][-1] == t
                    for k in ("potting_onion", "potting_tomato", "dish_pickup")
                )
                for i in roles
            ]
        )
        if kind and (t + 1) % 40 == 0:
            w = torch.tensor(work[-40:], dtype=torch.float32)
            adapt(
                human,
                partner,
                kind,
                rho,
                torch.stack(obs[-40:])[:, 1],
                torch.stack(act[-40:])[:, 1],
                (torch.tensor(rs[-40:]) + 0.25 * torch.tensor(shaped[-40:])) / 20,
                w[:, 1],
                w[:, 0],
                torch.from_numpy(encode(mdp, env.state)[1 - seat]),
                done,
            )
    assert done and info["episode"]["ep_length"] == 400
    assert np.isclose(sum(rs), info["episode"]["ep_sparse_r"])
    w = torch.tensor(work, dtype=torch.float32)
    drift = float((w[:200, 1].sum() - w[200:, 1].sum()) / 2)
    stats = {
        "reward": sum(rs),
        "drift": drift,
        "soups": sum(map(len, env.game_stats["soup_delivery"])),
    }
    return stats, (
        torch.stack(obs),
        torch.stack(act),
        torch.tensor(rs) + 0.25 * torch.tensor(shaped),
        w,
    )


def magic(z):
    return (z - z.detach()).exp()


def leader_step(bot, human, batch, method, rho, removed, lag, rev):
    x, a, reward, w = batch
    rlog = logprob(bot, x[:, 0], a[:, 0])
    hlog = logprob(human, x[:, 1], a[:, 1])
    cost = w[:, 1].clone()
    cost[200:] *= -1
    utility = reward / 20 - lag * cost
    r_obj = -(rlog * norm(discount(utility))).mean()
    if method.startswith("LOLA") or (
        method not in BASELINES and "Implicit" not in removed
    ):
        # Truncated DiCE preserves cross derivatives of joint action probabilities.
        z = (rlog + hlog).view(-1, 20).cumsum(1)
        joint = magic(z).flatten()
        h_obj = -(joint * (reward / 20)).mean()
        phi = tuple(human[-1].parameters())
        leader_h = torch.autograd.grad(
            -(joint * utility).mean(), phi, retain_graph=True
        )
        follower = torch.autograd.grad(h_obj, phi, create_graph=True)
        vec = [u.detach() for u in leader_h]
        if method.startswith("LOLA"):
            response = [0.02 * u for u in vec]
        else:
            # Damped Gauss-Newton curvature of the human policy. Hessian-vector
            # products are evaluated on actual visited states, never a payoff table.
            kl = F.kl_div(
                human(x[:, 1]).log_softmax(1),
                human(x[:, 1]).detach().softmax(1),
                reduction="batchmean",
            )
            grad = torch.autograd.grad(kl, phi, create_graph=True)
            eta = 0.01
            response = [torch.zeros_like(u) for u in vec]
            for _ in range((4, 8, 12)[rev]):
                hv = torch.autograd.grad(grad, phi, grad_outputs=vec, retain_graph=True)
                response = [s + eta * u for s, u in zip(response, vec, strict=True)]
                vec = [u - eta * (v + 0.5 * u) for u, v in zip(vec, hv, strict=True)]
            gamma = (0.95, 0.9, 0.8)[rev]
            scale = 1.0 if "Inertia" in removed else rho / (1 - gamma * (1 - rho))
            response = [scale * u for u in response]
        r_obj = r_obj - sum(
            (g * v.detach()).sum() for g, v in zip(follower, response, strict=True)
        )
    update(bot, r_obj, 0.007)


def population(job, mdp, layout, base, kind):
    path = job.base / job.key / job.phase / f"{layout}-{job.seed}-{kind}-pop.pt"
    if not path.exists():
        pop = []
        for i in range(3):
            policy = copy.deepcopy(base)
            seed_all(job.rng(f"{layout}-pop-{i}"))
            with torch.no_grad():
                policy[-1].weight.add_(0.015 * torch.randn_like(policy[-1].weight))
            snapshots = []
            for t in range(12):
                if t in (0, 6):
                    snapshots.append(copy.deepcopy(policy))
                _, (x, a, r, _w) = episode(
                    mdp, policy, policy, job.rng(f"{layout}-pop-{i}-{t}")
                )
                if kind == "MEP":
                    with torch.no_grad():
                        prob = torch.stack(
                            [m(x[:, 0]).softmax(-1) for m in pop + [policy]]
                        ).mean(0)
                        r = (
                            r
                            - 0.1
                            * prob.gather(1, a[:, 0, None])
                            .flatten()
                            .clamp_min(1e-7)
                            .log()
                        )
                loss = -sum(
                    (logprob(policy, x[:, k], a[:, k]) * norm(discount(r))).mean()
                    for k in (0, 1)
                )
                update(policy, loss, 0.01)
            pop.extend(snapshots + [policy] if kind == "FCP" else [policy])
        save(path, [p.state_dict() for p in pop])
    result = []
    for state in restore(path):
        p = copy.deepcopy(base)
        p.load_state_dict(state)
        result.append(p)
    return result


def train(job, name, mdp, base, method, removed):
    bot = copy.deepcopy(base)
    path = job.folder / name / f"{method}.pt"
    family = method.removesuffix("-Lag")
    lagged = method.endswith("-Lag") or (
        method not in BASELINES and "Barrier" not in removed
    )
    pool = (
        population(job, mdp, name, base, "MEP" if family == "MEP" else "FCP")
        if family in ("FCP", "MEP", "COLE")
        else []
    )
    if family == "COLE":
        pool = pool[2::3]
    total = 60 if job.testing else 24
    start = 0
    lag = 0.0
    payoff = np.zeros(len(pool))
    if path.exists():
        prior = restore(path)
        bot.load_state_dict(prior["bot"])
        start, lag = prior["step"], prior["lag"]
        payoff = np.array(prior["payoff"])
        for member in prior["new"]:
            p = copy.deepcopy(base)
            p.load_state_dict(member)
            pool.append(p)
    for t in range(start, total):
        seed = job.rng(f"{name}-train-{t}")
        rho = (0.2, 0.8)[(t // 3) % 2]
        kind = HUMANS[t % 3]
        partner = base
        if pool:
            if family == "COLE" and t % 12 == 0:
                if t:
                    pool.append(copy.deepcopy(bot))
                game = np.zeros((len(pool), len(pool)))
                for i, h in enumerate(pool):
                    for k in range(i, len(pool)):
                        game[i, k] = game[k, i] = episode(
                            mdp, h, pool[k], seed + i * 100 + k
                        )[0]["reward"]
                np.fill_diagonal(game, -np.inf)
                payoff = np.bincount(game.argmax(1), minlength=len(pool)).astype(float)
            weights = 1 / (1 + payoff)
            idx = np.random.default_rng(seed).choice(
                len(pool), p=weights / weights.sum()
            )
            partner = pool[idx] if family != "COLE" or t % 4 else copy.deepcopy(bot)
            kind = None
        stats, batch = episode(mdp, bot, partner, seed, kind, rho, seat=t % 2)
        if family == "MEP":
            payoff[idx] = 0.8 * payoff[idx] + 0.2 * stats["reward"]
        if lagged:
            lag = max(0.0, lag + 0.05 * (stats["drift"] - 0.25))
        leader_step(bot, partner, batch, method, rho, removed, lag, job.rev)
        if (t + 1) % 6 == 0:
            save(
                path,
                {
                    "step": t + 1,
                    "bot": bot.state_dict(),
                    "payoff": payoff.tolist(),
                    "lag": lag,
                    "new": [p.state_dict() for p in pool[3:]]
                    if family == "COLE"
                    else [],
                },
            )
    return bot


def run(job):
    results = {}
    methods = [FULL, *["No-" + k for k in OPTIONAL if k not in job.removed], *BASELINES]
    for layout in LAYOUTS:
        mdp = OvercookedGridworld.from_layout_name(layout)
        base = clone(job, mdp, layout)
        for method in methods:
            removed = set(job.removed) | {method.removeprefix("No-")}
            job.event(layout + "/" + method)
            # Baseline training and evaluation are invariant across revisions.
            current = replace(job, rev=0, removed=()) if method in BASELINES else job
            policy = train(current, layout, mdp, base, method, removed)
            blocks = []
            for kind in HUMANS:
                for rho in (0.2, 0.8):
                    trials = []
                    for i in range(6 if job.testing else 2):
                        label = f"{layout}/{kind}-{rho}-{i}"
                        trials.append(
                            current.cached(
                                method + "/" + label,
                                lambda mdp=mdp, policy=policy, base=base, label=label, kind=kind, rho=rho, i=i: (
                                    episode(
                                        mdp,
                                        policy,
                                        base,
                                        job.rng(label),
                                        kind,
                                        rho,
                                        i % 2,
                                    )[0]
                                ),
                            )
                        )
                    blocks.append((kind, rho, average(trials)))
            results.setdefault(method, []).append((layout, blocks))
    out = {}
    for method, layouts in results.items():
        flat = [v for _, b in layouts for _, _, v in b]
        row = average(flat)
        for name, rate in [("slow", 0.2), ("fast", 0.8)]:
            for k, v in average(
                v for _, b in layouts for _, r, v in b if r == rate
            ).items():
                row[k + "_" + name] = v
        for name, blocks in layouts:
            for k, v in average(x for _, _, x in blocks).items():
                row[name + "/" + k] = v
            for kind, rate, x in blocks:
                for k, v in x.items():
                    row[f"{name}/{kind}/{rate}/{k}"] = v
        out[method] = row
    return out


def gate(means, removed):
    full = means[FULL]
    failed = []
    for component in OPTIONAL:
        if component in removed:
            continue
        alt = means["No-" + component]
        good = full["reward"] > alt["reward"] and full["drift"] < alt["drift"]
        if component == "Inertia":
            good &= all(full[k] > alt[k] for k in ("reward_fast", "reward_slow"))
        if not good:
            failed.append(component)
    return failed
