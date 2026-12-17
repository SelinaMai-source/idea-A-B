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

from .basc_math import correction, magnitude, neumann, trust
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
BUDGETS = (0.20, 0.35, 0.50)
PRIMARY = 0.35
GRID = {
    f"Tune-{alpha}-{mu}": (alpha, mu)
    for alpha in (0.01, 0.02, 0.04)
    for mu in (0.25, 0.5)
}
CONTROLS = ("OldCost", "Anchor", "RawHVP", "InstantDual")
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
    "probe_ratio": 9.090490471099578,
    "norm_limit": 1.0,
    "grid": {k: list(v) for k, v in GRID.items()},
    "controls": list(CONTROLS),
    "ema_retention": 0.8,
    "ema_init": "budget",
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
    human: nn.Module
    windows: tuple | None


def episode(
    kit,
    robot,
    partner,
    seed,
    kind=None,
    rho=0.0,
    seat=0,
    weight=0.0,
    human=None,
    capture=True,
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
    windows = []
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
            if capture:
                with torch.no_grad():
                    z = human[:-1](torch.from_numpy(h[sl]))
                    windows.append((z, human[-1](z)))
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
    states = tuple(torch.cat(v) for v in zip(*windows)) if windows else None
    return stats, Trajectory(*map(torch.from_numpy, (x, h, a, r, work)), human, states)


def magic(z):
    return (z - z.detach()).exp()


def response_term(
    bot, human, batch, utility, lola, alpha, mu, at_windows=True, raw=False
):
    """Shared output perturbation at the policies that actually generated actions."""
    phi = tuple(human[-1].parameters())
    if at_windows:
        features, observed = batch.windows
        linear = F.linear(features, *phi)
        logits = observed + (linear - linear.detach())
    else:
        with torch.no_grad():
            features = human[:-1](batch.partner)
        logits = F.linear(features, *phi)
    rlog = logprob(bot, batch.x, batch.actions[:, 0])
    hlog = logits.log_softmax(-1).gather(1, batch.actions[:, 1:2]).flatten()
    joint = magic((rlog + hlog).view(-1, 20).cumsum(1)).flatten()
    leader = torch.autograd.grad(-(joint * utility).mean(), phi, retain_graph=True)
    # A local common-reward surrogate. No leader work cost enters this gradient.
    follower = torch.autograd.grad(
        -(joint * batch.reward / 20).mean(), phi, create_graph=True
    )
    if lola:
        inv = [g.detach() for g in leader]
        scale = 0.02
    else:
        kl = F.kl_div(
            logits.log_softmax(1), logits.detach().softmax(1), reduction="batchmean"
        )
        grad = torch.autograd.grad(kl, phi, create_graph=True)

        def hvp(vec):
            return torch.autograd.grad(grad, phi, grad_outputs=vec, retain_graph=True)

        eta = 1.0 / (1.0 + float(features.square().sum(1).mean()))
        inv = neumann(leader, hvp, eta, mu, CONFIG["neumann"])
        scale = 1.0 if raw else alpha / (0.02 * CONFIG["probe_ratio"])
    response = inv if raw else trust(inv, scale, CONFIG["norm_limit"])
    size = float(magnitude(inv))
    return correction(follower, response), [
        size,
        size * scale,
        float(magnitude(response)),
        float(not raw and size * scale > CONFIG["norm_limit"]),
    ]


def flat_gradient(loss, bot, retain=True):
    return torch.cat(
        [
            x.flatten()
            for x in torch.autograd.grad(
                loss, tuple(bot.parameters()), retain_graph=retain
            )
        ]
    )


def hogging(work):
    excess = (work[:, 0] - work[:, 1]).cumsum(0)
    return excess.clamp_min(0) / torch.arange(1, len(work) + 1, device=work.device)


def dual_update(lag, ema, drift, budget, instant=False):
    ema = drift if instant else 0.8 * ema + 0.2 * drift
    return min(
        CONFIG["lag_max"], max(0.0, lag + CONFIG["lag_rate"] * (ema - budget))
    ), ema


TRACE = (
    "reward",
    "soups",
    "drift",
    "shaping",
    "lambda_post",
    "lambda_used",
    "drift_ema",
    "hogging_sum",
    "signed_cost_sum",
    "cost_sum",
    "response_raw",
    "response_before_clip",
    "response_norm",
    "response_clipped",
    "ppo_norm",
    "correction_norm",
    "correction_cos",
    "correction_over_ppo",
    "end_norm",
    "end_cos",
    "end_relative_error",
    "actor_clip_fraction",
)


def leader_step(
    bot, critic, opt, human, batch, method, lag, choice=(0.02, 0.5), control=None
):
    proxy = hogging(batch.work)
    signed = batch.work[:, 1].clone() * 0.5
    signed[200:] *= -1
    cost = signed if control == "OldCost" else proxy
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
    diagnostics = [0.0] * 11
    clipped = 0
    for epoch in range(CONFIG["epochs"]):
        logits = bot(x)
        log = logits.log_softmax(1)
        ratio = (log.gather(1, a[:, None]).flatten() - old).exp()
        clip = CONFIG["clip"]
        loss = -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
        loss += CONFIG["entropy"] * (log.exp() * log).sum(1).mean()
        loss += 0.5 * F.mse_loss(critic(x).flatten(), target)
        if epoch == 0 and (method in (FULL, "No-Barrier") or method.startswith("LOLA")):
            assert batch.windows is not None
            lola = method.startswith("LOLA")
            args = (bot, human, batch, utility, lola, *choice)
            term, norms = response_term(
                *args, at_windows=control != "Anchor", raw=control == "RawHVP"
            )
            g = flat_gradient(term, bot)
            p = flat_gradient(loss, bot)
            end, _ = response_term(*args, at_windows=False, raw=control == "RawHVP")
            ge = flat_gradient(end, bot, False)
            diagnostics = [
                *norms,
                float(p.norm()),
                float(g.norm()),
                float(F.cosine_similarity(p, g, dim=0)),
                float(g.norm() / p.norm().clamp_min(1e-10)),
                float(ge.norm()),
                float(F.cosine_similarity(g, ge, dim=0)),
                float((ge - g).norm() / g.norm().clamp_min(1e-10)),
            ]
            loss += term
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clipped += int(
            nn.utils.clip_grad_norm_(bot.parameters(), 0.5, error_if_nonfinite=True)
            > 0.5
        )
        nn.utils.clip_grad_norm_(critic.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
    return [
        float(proxy.sum()),
        float(signed.sum()),
        float(cost.sum()),
        *diagnostics,
        clipped / CONFIG["epochs"],
    ]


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


def train(job, kit, base, anchor, method, budget, path, choice, control=None):
    choice = tuple(choice)
    spec = (method, budget, choice, control)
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
    ema = budget
    lag = 0.0
    start = 0
    payoff = np.zeros(len(pool))
    trace = []
    if path.exists():
        ck = restore(path)
        if ck["spec"] != spec:
            raise ValueError("Training configuration changed")
        ema = ck["ema"]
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
        partner_model = partner if control == "Anchor" else b.human
        diagnostics = leader_step(
            bot, critic, opt, partner_model, b, method, lag, choice, control
        )
        used = lag
        if method in CONSTRAINED or method == "No-Implicit":
            lag, ema = dual_update(
                lag, ema, stats["drift"], budget, control == "InstantDual"
            )
        trace.append(
            [
                stats["reward"],
                stats["soups"],
                stats["drift"],
                alpha,
                lag,
                used,
                ema,
                *diagnostics,
            ]
        )
        if len(trace[-1]) != len(TRACE) or not np.isfinite(trace[-1]).all():
            raise ValueError("Invalid diagnostics")
        if (t + 1) % 12 == 0 or t + 1 == total:
            save(
                path,
                {
                    "step": t + 1,
                    "spec": spec,
                    "ema": ema,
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
            kit,
            bot,
            anchor,
            seed,
            kind,
            rho,
            seat,
            weight=0.0,
            human=human,
            capture=False,
        )
        rows.append(stats)
    return rows


def specs():
    for budget in [PRIMARY, *[b for b in BUDGETS if b != PRIMARY]]:
        for m in METHODS if budget == PRIMARY else CONSTRAINED:
            yield m, budget


def work_items(group):
    if group == "tune":
        return [(m, PRIMARY) for m in GRID]
    if group == "main":
        return list(specs())
    if group == "controls":
        return [(m, PRIMARY) for m in CONTROLS]
    raise ValueError(group)


def cell(job, layout, method, budget):
    return job.folder / layout / f"{method}-{budget}"


def run_layout(job, layout, group, choice, block=None):
    if job.testing:
        from .basc_study import check_lock

        check_lock(job)
        if (
            block
            or group != "main"
            or list(choice) != read(job.base / "freeze.json")["choice"]
        ):
            raise ValueError("Test selection changed")
    mdp = OvercookedGridworld.from_layout_name(layout)
    kit = Kitchen(mdp)
    anchor = clone(job, mdp, layout)
    warm = job.folder / layout / "initial.pt"
    if not warm.exists():
        save(warm, warmup(layout, job.seed).state_dict())
    base = net(DIM)
    base.load_state_dict(restore(warm))
    for method, budget in block or work_items(group):
        control = method if method in CONTROLS else None
        params = GRID.get(method, choice)
        policy = FULL if method in GRID or control else method
        folder = cell(job, layout, method, budget)
        if (folder / "complete.json").exists():
            continue
        print(job.phase, job.seed, layout, method, budget, flush=True)
        write(
            job.folder
            / layout
            / (
                "progress-" + group + "-" + (block or work_items(group))[0][0] + ".json"
            ),
            {
                "seed": job.seed,
                "layout": layout,
                "method": method,
                "budget": budget,
                "phase": job.phase,
            },
        )
        bot, trace = train(
            job, kit, base, anchor, policy, budget, folder / "train.pt", params, control
        )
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
        write(
            folder / "complete.json",
            {"records": records, "trace": trace, "choice": list(params)},
        )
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
    for k in ("reward", "soups"):
        if full[k] <= means["No-Implicit"][k]:
            failed.append("full vs No-Implicit/" + k)
    if full["drift"] >= implicit["drift"]:
        failed.append("drift vs No-Barrier")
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
    for other in BASELINES[4:]:
        for e in range(1, HORIZON + 1):
            k = f"cumulative_{e}"
            if full[k] <= means[other][k]:
                failed.append(f"persistent/{other}/{k}")
        for k in ("final_ep_soups", "final_ep_drift"):
            if METRICS[k] * (full[k] - means[other][k]) <= 0:
                failed.append("persistent/" + other + "/" + k)
    return failed
