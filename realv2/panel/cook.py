"""Official Overcooked-AI 2.0.0, six actions, 400 steps. All leaders use the
same supervised warm start and PPO budget. The human starts from gameplay BC.
Training shaping decays to zero at 65%. Evaluation and online evaluation-time
human learning receive sparse reward only. Drift is the decline in partner pot
additions and dish pickups per 100 steps between halves, a behavioral proxy.
Each fixed-seat five-episode deployment keeps one adapting partner."""

import ast
import copy
import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState
from torch import nn

from realv2.core import LAB, read, write

from .common import restore, save, seed_all
from .kitchen import DIM, Kitchen, net, warmup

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
OPTIONAL = ("Implicit", "Barrier")
METHODS = (FULL, "No-Implicit", "No-Barrier", *BASELINES)
CONSTRAINED = (FULL, *BASELINES[4:])
BUDGETS = (0.0, 1.0, 2.0)
PRIMARY = 1.0
HORIZON = 5
METRICS = {
    "reward": 1,
    "soups": 1,
    "drift": -1,
    "long_horizon_reward": 1,
    "final_ep_reward": 1,
    "final_ep_soups": 1,
    "final_ep_drift": -1,
}
CONFIG = {
    "dev": 72,
    "test": 144,
    "anneal": 0.65,
    "epochs": 3,
    "lr": 0.00015,
    "entropy": 0.01,
    "discount": 0.99,
    "gae": 0.95,
    "clip": 0.2,
    "lag_rate": 0.025,
    "lag_max": 0.5,
    "neumann": 8,
    "horizon": HORIZON,
    "budgets": list(BUDGETS),
    "primary": PRIMARY,
    "dev_pairs": 1,
    "test_pairs": 2,
}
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


def shaping(t, total):
    return max(0.0, 1 - t / (CONFIG["anneal"] * (total - 1)))


def human_input(kit, state, i):
    # Single-view equivalent of the official 26-map lossless encoding. Check
    # against upstream at actual rollout start and in the integration test.
    mdp = kit.mdp
    if not hasattr(kit, "static"):
        kit.static = (
            encode(mdp, mdp.get_standard_start_state())[0]
            .reshape(*mdp.shape, 26)
            .copy()
        )
        kit.static[:, :, :10] = 0
        kit.pots = set(mdp.get_pot_locations())
    z = kit.static.copy()
    if state.timestep > 360:
        z[:, :, 25] = 1
    for j in (0, 1):
        a = state.players[i ^ j]
        cell = z[a.position]
        cell[j] = 1
        cell[2 + 4 * j + Direction.DIRECTION_TO_INDEX[a.orientation]] = 1
    for o in state.all_objects_list:
        cell = z[o.position]
        if o.name == "soup":
            pot = o.position in kit.pots
            ix = 16 if pot and o.is_idle else 18
            cell[ix] += o.ingredients.count("onion")
            cell[ix + 1] += o.ingredients.count("tomato")
            if ix == 18:
                if pot:
                    cell[20] += o.cook_time - o._cooking_tick
                cell[21] += float(not pot or o.is_ready)
        else:
            cell[{"dish": 22, "onion": 23, "tomato": 24}[o.name]] += 1
    return z.ravel()


def fast_policy(model):
    # Pre-extract CPU parameters, with single-thread BLAS, for 400 small forwards.
    w, b, u, c, v, d = [p.detach().numpy() for p in model.parameters()]

    def logits(x):
        return v @ np.maximum(0, u @ np.maximum(0, w @ x + b) + c) + d

    return logits


def sample(logits, unif):
    c = np.exp(logits - logits.max()).cumsum()
    return min(5, int(np.searchsorted(c, unif * c[-1])))


@dataclass
class Trajectory:
    x: torch.Tensor
    partner: torch.Tensor
    actions: torch.Tensor
    reward: torch.Tensor
    work: torch.Tensor


def episode(
    kit, robot, partner, seed, kind=None, rho=0.0, seat=0, weight=0.0, human=None
):
    env = OvercookedEnv.from_mdp(kit.mdp, horizon=400, info_level=0)
    if human is None:
        human = copy.deepcopy(partner) if kind else partner
    roles = (seat, 1 - seat)
    bot_fn, h_fn = fast_policy(robot), fast_policy(human)
    rnd = np.random.default_rng(seed).random((400, 2))
    x = np.empty((400, DIM), np.float32)
    h = np.empty((400, human[0].in_features), np.float32)
    a = np.empty((400, 2), np.int64)
    r = np.empty(400, np.float32)
    sparse = 0.0
    work = np.zeros((400, 2), np.float32)
    for t in range(400):
        x[t] = kit.describe(env.state, seat)[0]
        h[t] = (
            human_input(kit, env.state, 1 - seat)
            if kind
            else kit.describe(env.state, 1 - seat)[0]
        )
        if t == 0 and kind and not hasattr(kit, "checked"):
            np.testing.assert_array_equal(h[t], encode(kit.mdp, env.state)[1 - seat])
            kit.checked = True
        a[t] = (sample(bot_fn(x[t]), rnd[t, 0]), sample(h_fn(h[t]), rnd[t, 1]))
        _, reward, done, info = env.step(
            tuple(Action.ALL_ACTIONS[a[t, i]] for i in roles)
        )
        sparse += float(reward)
        r[t] = reward + weight * sum(info["shaped_r_by_agent"])
        for j, i in enumerate(roles):
            work[t, j] = sum(
                bool(env.game_stats[k][i]) and env.game_stats[k][i][-1] == t
                for k in ("potting_onion", "potting_tomato", "dish_pickup")
            )
        if kind and (t + 1) % 40 == 0:
            sl = slice(t - 39, t + 1)
            adapt(
                human,
                partner,
                kind,
                rho,
                torch.from_numpy(h[sl]),
                torch.from_numpy(a[sl, 1]),
                torch.from_numpy(r[sl]) / 20,
                torch.from_numpy(work[sl, 1]),
                torch.from_numpy(work[sl, 0]),
                torch.from_numpy(human_input(kit, env.state, 1 - seat)),
                done,
            )
    assert (
        done
        and info["episode"]["ep_length"] == 400
        and np.isclose(sparse, info["episode"]["ep_sparse_r"])
    )
    stats = {
        "reward": sparse,
        "soups": sum(map(len, env.game_stats["soup_delivery"])),
        "drift": float((work[:200, 1].sum() - work[200:, 1].sum()) / 2),
    }
    return stats, Trajectory(*map(torch.from_numpy, (x, h, a, r, work)))


def magic(z):
    return (z - z.detach()).exp()


def response_term(bot, human, batch, utility, lola):
    # Estimate the local response at the anchor using real joint trajectories.
    rlog = logprob(bot, batch.x, batch.actions[:, 0])
    hlog = logprob(human, batch.partner, batch.actions[:, 1])
    joint = magic((rlog + hlog).view(-1, 20).cumsum(1)).flatten()
    phi = tuple(human[-1].parameters())
    leader = torch.autograd.grad(-(joint * utility).mean(), phi, retain_graph=True)
    follower = torch.autograd.grad(
        -(joint * batch.reward / 20).mean(), phi, create_graph=True
    )
    vec = [u.detach() for u in leader]
    if lola:
        response = [0.02 * u for u in vec]
    else:
        logits = human(batch.partner)
        kl = F.kl_div(
            logits.log_softmax(1), logits.detach().softmax(1), reduction="batchmean"
        )
        grad = torch.autograd.grad(kl, phi, create_graph=True)
        # Conservative step based on the output-layer Fisher trace bound.
        features = human[:-1](batch.partner).detach()
        eta = 1.0 / (1.0 + float(features.square().sum(1).mean()))
        response = [torch.zeros_like(u) for u in vec]
        for _ in range(CONFIG["neumann"]):
            hv = torch.autograd.grad(grad, phi, grad_outputs=vec, retain_graph=True)
            response = [s + eta * u for s, u in zip(response, vec, strict=True)]
            vec = [u - eta * (v + 0.5 * u) for u, v in zip(vec, hv, strict=True)]
    return -sum((g * v.detach()).sum() for g, v in zip(follower, response, strict=True))


def leader_step(bot, critic, opt, human, batch, method, lag):
    cost = batch.work[:, 1].clone() * 0.5
    cost[200:] *= -1
    utility = batch.reward / 20 - lag * cost
    x = batch.x
    a = batch.actions[:, 0]
    with torch.no_grad():
        old = logprob(bot, x, a)
        v = critic(x).flatten()
        td = utility + CONFIG["discount"] * F.pad(v[1:], (0, 1)) - v
        adv = discount(td, CONFIG["discount"] * CONFIG["gae"])
        target = v + adv
        adv = norm(adv)
    for _ in range(CONFIG["epochs"]):
        logits = bot(x)
        log = logits.log_softmax(1)
        ratio = (log.gather(1, a[:, None]).flatten() - old).exp()
        clip = CONFIG["clip"]
        loss = -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
        loss += CONFIG["entropy"] * (log.exp() * log).sum(1).mean()
        loss += 0.5 * F.mse_loss(critic(x).flatten(), target)
        if method in (FULL, "No-Barrier") or method.startswith("LOLA"):
            loss += response_term(bot, human, batch, utility, method.startswith("LOLA"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for model in (bot, critic):
            nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()


def population(job, kit, base, kind):
    layout = kit.mdp.layout_name
    path = job.folder / layout / f"{kind}-pop.pt"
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
                _, b = episode(
                    kit,
                    policy,
                    policy,
                    job.rng(f"{layout}-pop-{i}-{t}"),
                    weight=shaping(t, 12),
                )
                r = b.reward
                if kind == "MEP":
                    with torch.no_grad():
                        prob = torch.stack(
                            [m(b.x).softmax(-1) for m in pop + [policy]]
                        ).mean(0)
                        r = (
                            r
                            - 0.1
                            * prob.gather(1, b.actions[:, 0, None])
                            .flatten()
                            .clamp_min(1e-7)
                            .log()
                        )
                loss = -sum(
                    (logprob(policy, x, b.actions[:, k]) * norm(discount(r))).mean()
                    for k, x in enumerate([b.x, b.partner])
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


def train(job, kit, base, anchor, method, budget, path):
    layout = kit.mdp.layout_name
    total = CONFIG[job.phase]
    seed_all(job.rng(f"{layout}/critic"))
    bot = copy.deepcopy(base)
    critic = nn.Sequential(
        nn.Linear(DIM, 128), nn.Tanh(), nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1)
    )
    opt = torch.optim.Adam(
        [
            {"params": bot.parameters(), "lr": CONFIG["lr"]},
            {"params": critic.parameters(), "lr": 0.001},
        ]
    )
    family = method.removesuffix("-Lag")
    pool = (
        population(job, kit, base, "MEP" if family == "MEP" else "FCP")
        if family in ("FCP", "MEP", "COLE")
        else []
    )
    if family == "COLE":
        pool = pool[2::3]
    lag = 0.0
    start = 0
    payoff = np.zeros(len(pool))
    trace = []
    if path.exists():
        ck = restore(path)
        bot.load_state_dict(ck["bot"])
        critic.load_state_dict(ck["critic"])
        opt.load_state_dict(ck["opt"])
        lag, start, trace = ck["lag"], ck["step"], ck["trace"]
        payoff = np.asarray(ck["payoff"])
        for state in ck["members"]:
            member = copy.deepcopy(base)
            member.load_state_dict(state)
            pool.append(member)
    for t in range(start, total):
        seed = job.rng(f"{layout}/train/{t}")
        rho = (0.2, 0.8)[(t // 3) % 2]
        kind = HUMANS[t % 3]
        partner = anchor
        if pool:
            if family == "COLE" and t % 24 == 0:
                if t:
                    pool.append(copy.deepcopy(bot))
                game = np.zeros((len(pool), len(pool)))
                for i in range(len(pool)):
                    for j in range(i + 1, len(pool)):
                        game[i, j] = game[j, i] = episode(
                            kit, pool[i], pool[j], seed + 100 * i + j
                        )[0]["reward"]
                np.fill_diagonal(game, -np.inf)
                payoff = np.bincount(game.argmax(1), minlength=len(pool)).astype(float)
            weights = 1 / (1 + payoff)
            idx = np.random.default_rng(seed).choice(
                len(pool), p=weights / weights.sum()
            )
            partner = pool[idx] if family != "COLE" or t % 4 else copy.deepcopy(bot)
            kind = None
        alpha = shaping(t, total)
        stats, b = episode(kit, bot, partner, seed, kind, rho, (t // 6) % 2, alpha)
        if family == "MEP":
            payoff[idx] = 0.8 * payoff[idx] + 0.2 * stats["reward"]
        leader_step(bot, critic, opt, partner, b, method, lag)
        if method in CONSTRAINED or method == "No-Implicit":
            lag = float(
                np.clip(
                    lag + CONFIG["lag_rate"] * (stats["drift"] - budget),
                    0,
                    CONFIG["lag_max"],
                )
            )
        trace.append([stats["reward"], stats["soups"], stats["drift"], alpha, lag])
        if (t + 1) % 12 == 0 or t + 1 == total:
            save(
                path,
                {
                    "step": t + 1,
                    "bot": bot.state_dict(),
                    "critic": critic.state_dict(),
                    "opt": opt.state_dict(),
                    "payoff": payoff.tolist(),
                    "members": [m.state_dict() for m in pool[3:]]
                    if family == "COLE"
                    else [],
                    "lag": lag,
                    "trace": trace,
                },
            )
    return bot.eval(), trace


def deploy(job, kit, bot, anchor, kind, rho, seat, trial):
    # One deepcopy per chain. A fresh environment does not reset the human.
    human = copy.deepcopy(anchor)
    rows = []
    for e in range(HORIZON):
        seed = job.rng(f"{kit.mdp.layout_name}/deploy/{kind}/{rho}/{seat}/{trial}/{e}")
        stats, _ = episode(
            kit, bot, anchor, seed, kind, rho, seat, weight=0.0, human=human
        )
        rows.append(stats)
    return rows


def specs():
    for budget in [PRIMARY, *[b for b in BUDGETS if b != PRIMARY]]:
        for m in METHODS if budget == PRIMARY else CONSTRAINED:
            yield m, budget


def cell(job, layout, method, budget):
    return job.folder / layout / f"{method}-{budget}"


def run_layout(job, layout):
    if job.testing:
        from .basc_study import check_lock

        check_lock(job)
    mdp = OvercookedGridworld.from_layout_name(layout)
    kit = Kitchen(mdp)
    anchor = clone(job, mdp, layout)
    warm = job.folder / layout / "initial.pt"
    if not warm.exists():
        save(warm, warmup(layout, job.seed).state_dict())
    base = net(DIM)
    base.load_state_dict(restore(warm))
    for method, budget in specs():
        folder = cell(job, layout, method, budget)
        if (folder / "complete.json").exists():
            continue
        print(job.phase, job.seed, layout, method, budget, flush=True)
        write(
            job.folder / layout / "progress.json",
            {
                "seed": job.seed,
                "layout": layout,
                "method": method,
                "budget": budget,
                "phase": job.phase,
            },
        )
        bot, trace = train(job, kit, base, anchor, method, budget, folder / "train.pt")
        records = {}
        for kind in HUMANS:
            for rho in (0.2, 0.8):
                for seat in (0, 1):
                    for trial in range(CONFIG[job.phase + "_pairs"]):
                        label = f"{kind}-{rho}-{seat}-{trial}"
                        file = folder / (label + ".json")
                        if not file.exists():
                            write(
                                file,
                                deploy(job, kit, bot, anchor, kind, rho, seat, trial),
                            )
                        records[label] = read(file)
        write(folder / "complete.json", {"records": records, "trace": trace})
        print(
            "completed",
            job.seed,
            layout,
            method,
            budget,
            "soups",
            np.mean([v[0]["soups"] for v in records.values()]),
            flush=True,
        )


def gate(means, sweep):
    """Predeclared dev decision, including a drift-matched envelope comparison."""
    failed = []
    full = means[FULL]
    implicit = means["No-Barrier"]
    for layout in LAYOUTS[:4]:
        if full[layout + "/soups"] <= 0.6:
            failed.append("skill/" + layout)
    for other in ("No-Implicit", *BASELINES[:4]):
        for k in ("reward", "soups"):
            if implicit[k] <= means[other][k]:
                failed.append("mechanism/" + other + "/" + k)
    if full["drift"] > PRIMARY:
        failed.append("primary drift budget")
    for other in BASELINES[4:]:
        if (
            means[other]["drift"] <= PRIMARY
            and full["reward"] <= means[other]["reward"]
        ):
            failed.append("primary feasible reward/" + other)
        # Require each competing point to be weakly dominated, with a strict
        # improvement somewhere against that baseline. No extrapolation.
        strict = False
        for target in sweep[other].values():
            margin = [
                p
                for p in sweep[FULL].values()
                if p["drift"] <= target["drift"] and p["reward"] >= target["reward"]
            ]
            if not margin:
                failed.append("frontier/" + other)
                break
            strict |= any(
                p["drift"] < target["drift"] or p["reward"] > target["reward"]
                for p in margin
            )
        else:
            if not strict:
                failed.append("frontier tie/" + other)
    for other in ("No-Barrier", *BASELINES[4:]):
        for k in ("long_horizon_reward", "final_ep_soups", "final_ep_drift"):
            if METRICS[k] * (full[k] - means[other][k]) <= 0:
                failed.append("persistent/" + other + "/" + k)
    return failed
