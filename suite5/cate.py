"""Matched closed-loop intervention trials and causal optimal stopping."""

from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from suite3 import stop as sim
from suite4 import stopping as v4
from suite4.core import result

cook = sim.cook
T = sim.T
LENGTH = 10
ARMS = ("production", "clear_lane")
FULL = "CATE-DOS"
NEVER = "No-Intervention"
V4 = "A-DOS-v4"
NO_EFFECT = "No-CATE"
MYOPIC = "No-Lookahead"


def skill(kit, state, seat, arm, step, rng):
    """Replan from the current public state throughout the ten-step treatment."""
    if arm == 1 and step < 3:
        me, partner = state.players[seat], state.players[1 - seat]
        x, y = me.position
        a, b = partner.position
        dx, dy = partner.orientation
        if (x, y) == (a + dx, b + dy):
            candidates = []
            for index, (u, v) in enumerate(cook.Action.ALL_ACTIONS[:4]):
                if (x + u, y + v) in kit.floor - {(a, b)}:
                    # Prefer leaving the partner's line of motion.
                    candidates.append((abs(dx * v - dy * u), index))
            if candidates:
                return max(candidates)[1]
    return kit.teacher(state, kit.describe(state, seat), rng)


def summarize(layout, frames, seat):
    cells, held = frames[-1][:2]
    pos = len({x[0] for x in frames})
    items = len({x[1] for x in frames})
    moves = sum(a < 4 for x in frames for a in x[2])
    reward = sum(x[3] for x in frames)
    text = (
        f"Kitchen {layout}. In 10 frames the pair attempted {moves} moves, occupied "
        f"{pos} joint positions, held {items} item configurations and scored {reward:g}. "
        f"Now at {cells}, holding {held}."
    )
    blocked = pos <= 2 and items == 1 and reward == 0 and moves >= 4
    fields = [moves / 20, pos / 10, items / 10, reward / 20, int(blocked)]
    fields += [int(layout == l) for l in cook.LAYOUTS]
    for i in (seat, 1 - seat):
        fields.extend(q / 10 for q in cells[i])
        fields.extend(
            int(held[i] == k) for k in (None, "onion", "tomato", "dish", "soup")
        )
    return text, blocked, fields


def play(kit, policy, uniforms, seat, trigger=None, arm=0):
    """The normal policy draws both actions even during the intervention."""
    env = cook.OvercookedEnv.from_mdp(kit.mdp, horizon=400, info_level=0)
    frames, choices, actions = [], [], []
    changed = duration = 0
    rng = np.random.default_rng(7919 + (trigger or 0))
    for t in range(400):
        state = env.state
        acts = [
            cook.sample(policy(cook.human_input(kit, state, i)), uniforms[t, i])
            for i in (0, 1)
        ]
        if trigger is not None and trigger <= t < trigger + LENGTH:
            move = skill(kit, state, seat, arm, t - trigger, rng)
            if not 0 <= move < 6:
                raise ValueError("invalid macro action")
            changed += int(acts[seat] != move)
            acts[seat] = move
            duration += 1
        actions.append(tuple(acts))
        if trigger is None:
            pos = tuple(p.position for p in state.players)
            held = tuple(
                p.held_object.name if p.has_object() else None for p in state.players
            )
        _, r, done, _ = env.step(tuple(cook.Action.ALL_ACTIONS[a] for a in acts))
        if done != (t == 399):
            raise ValueError("unexpected episode horizon")
        if trigger is None:
            frames.append((pos, held, acts, float(r)))
            if len(frames) == 10:
                choices.append(summarize(kit.mdp.layout_name, frames, seat))
                frames = []
    if trigger is not None and duration != LENGTH:
        raise ValueError("truncated recovery")
    soups = sum(map(len, env.game_stats["soup_delivery"]))
    work = sum(
        len(env.game_stats[k][1 - seat])
        for k in ("potting_onion", "potting_tomato", "dish_pickup")
    )
    return SimpleNamespace(
        soups=soups, work=work, choices=choices, actions=actions, changed=changed
    )


def matched(kit, policy, seed, seat):
    u = np.random.default_rng(seed).random((400, 2))
    base = play(kit, policy, u, seat)
    start = next((i for i in range(32) if base.choices[i][1]), 31)
    alternatives = []
    for t in range(T):
        tick = 10 * (start + t + 1)
        pair = []
        for a in range(len(ARMS)):
            alt = play(kit, policy, u, seat, tick, a)
            if alt.actions[:tick] != base.actions[:tick]:
                raise ValueError("divergent untreated prefix")
            pair.append([alt.soups - base.soups, alt.work, alt.changed])
        alternatives.append(pair)
    obs, _, states = zip(*base.choices[start : start + T], strict=True)
    return {
        "seed": seed,
        "seat": seat,
        "start": start,
        "obs": obs,
        "state": states,
        "future": [int(x[1]) for x in base.choices[start + 1 : start + 1 + T]],
        "soups": base.soups,
        "work": base.work,
        "alternatives": alternatives,
    }


def collect(j):
    groups = {p: [] for p in ("fit", "calibration", j.split)}
    for layout in cook.LAYOUTS:
        kit = cook.Kitchen(cook.OvercookedGridworld.from_layout_name(layout))
        policy = cook.fast_policy(sim.clone_train(j.run, j.seed, kit.mdp, layout))
        for phase, rows in groups.items():
            for rep in range(j.spec["trials_per_layout"][phase]):
                seed = j.rng("cate-v5", phase, layout, rep)
                file = j.common / "pairs" / phase / layout / f"{rep}.json"
                r = j.cached(
                    file,
                    lambda seed=seed, seat=rep % 2, kit=kit, policy=policy: matched(
                        kit, policy, seed, seat
                    ),
                )
                if (r["seed"], r["seat"]) != (seed, rep % 2):
                    raise ValueError("stale trial")
                rows.append(r)
            print("paired", phase, layout, len(rows), flush=True)
    ids = [r["seed"] for rows in groups.values() for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("non-disjoint paired trial seeds")
    return groups["fit"], groups["calibration"], groups[j.split]


def friction(paths, work, scale):
    return (
        0.22 * np.maximum(0, work - paths[..., 1]) / scale
        + 0.025 * paths[..., 2] / LENGTH
    )


class Effects(nn.Module):
    """Shared wait head plus two paired residuals parameterizing Q(assist)."""

    def __init__(self, n):
        super().__init__()
        self.gru = nn.GRU(n, 32, batch_first=True)
        self.head = nn.Linear(32, 5)

    def forward(self, x):
        features, _ = self.gru(x)
        out = self.head(features)
        wait = out[:, :, :1]
        return features, wait, wait + out[:, :, 1:3], out[:, :, 3:5]


def estimate(train, observations, seed, rev):
    """Only the fitting sample provides outcomes. Predict every potential skill."""
    sim.seed_all(seed)
    x = torch.tensor([r["state"] for r in train], dtype=torch.float32)
    z = torch.as_tensor(np.asarray(observations), dtype=torch.float32)
    work = np.array([r["work"] for r in train])
    scale = max(1.0, float(work.mean()))
    pairs = np.array([r["alternatives"] for r in train])
    base = torch.tensor([r["soups"] for r in train], dtype=torch.float32)[:, None, None]
    dy = torch.tensor(pairs[..., 0], dtype=torch.float32)
    penalty = torch.tensor(
        friction(pairs, work[:, None, None], scale), dtype=torch.float32
    )
    predictions = []
    for _ in range(1 if rev == 0 else 3):
        model = Effects(x.shape[-1])
        opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.02)
        for _ in range(50):
            for idx in torch.randperm(len(x)).split(48):
                _, wait, assist, cost = model(x[idx])
                loss = (assist - wait - dy[idx]).square().mean()
                loss += 0.15 * (
                    (wait - base[idx]).square().mean()
                    + (assist - base[idx] - dy[idx]).square().mean()
                )
                loss += 4 * (cost - penalty[idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        with torch.no_grad():
            predictions.append(model(z))
    hidden, wait, assist, cost = [
        torch.stack(p).mean(0).numpy() for p in zip(*predictions, strict=True)
    ]
    return (
        hidden,
        assist - wait,
        cost.clip(min=0),
        scale,
    )


def event_estimate(train, observations, scale, seed, rev):
    """Fit the detector and work loss independently of all soup outcomes."""
    sim.seed_all(seed)
    x = torch.tensor([r["state"] for r in train], dtype=torch.float32)
    z = torch.as_tensor(observations, dtype=torch.float32)
    future = torch.tensor([r["future"] for r in train], dtype=torch.float32)
    work = np.array([r["work"] for r in train])
    pairs = np.array([r["alternatives"] for r in train])
    fee = torch.tensor(friction(pairs, work[:, None, None], scale), dtype=torch.float32)
    predictions = []
    for _ in range(1 if rev == 0 else 3):
        model = nn.GRU(x.shape[-1], 32, batch_first=True)
        head = nn.Linear(32, 3)
        params = [*model.parameters(), *head.parameters()]
        opt = torch.optim.AdamW(params, lr=0.006, weight_decay=0.02)
        for _ in range(50):
            for idx in torch.randperm(len(x)).split(48):
                scores = head(model(x[idx])[0])
                loss = F.binary_cross_entropy_with_logits(scores[:, :, 0], future[idx])
                loss += 4 * (scores[:, :, 1:] - fee[idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
        with torch.no_grad():
            states = model(z)[0]
            scores = head(states)
            predictions.append((states, scores[:, :, 0].sigmoid(), scores[:, :, 1:]))
    hidden, p, cost = [
        torch.stack(p).mean(0).numpy() for p in zip(*predictions, strict=True)
    ]
    return hidden, p, cost.clip(min=0)


def design(x):
    return np.concatenate((np.ones((*x.shape[:2], 1)), x), axis=2)


def ridge(x, y, z, weight):
    reg = np.eye(x.shape[1]) * weight
    reg[0, 0] = 1e-7
    return z @ np.linalg.solve(x.T @ x + reg, x.T @ y)


def backward(features, immediate, calibration_targets, weight):
    """First n trajectories fit continuation. Held-out outcomes never enter."""
    n = len(calibration_targets)
    charges = sim.CHARGES[None, :]
    myopic = immediate[:, None, :] - charges[:, :, None]
    value = np.zeros((n, charges.shape[-1]))
    delta = np.empty_like(myopic)
    for t in reversed(range(T)):
        z = features[:, t]
        continuation = ridge(z[:n], value, z, weight).clip(min=0)
        delta[:, :, t] = myopic[:, :, t] - continuation
        value = np.where(
            delta[:n, :, t] >= 0, calibration_targets[:, t, None] - charges, value
        )
    return delta, myopic


def select(rows, arms):
    actions = []
    for r, a in zip(rows, arms, strict=True):
        paths = [r["alternatives"][t][choice] for t, choice in enumerate(a)]
        actions.append({"obs": r["obs"], "actions": [*paths, [0, r["work"], 0]]})
    return actions


def stop_rules(j, train, cal, frozen):
    n = len(cal)
    rows = cal + frozen
    states = np.array([r["state"] for r in rows])
    h, effect, cost, scale = estimate(train, states, j.seed, j.rev)
    net = effect - cost
    arms = net.argmax(-1)
    calibration = select(cal, arms[:n])
    actions = np.array([r["actions"] for r in calibration])
    fee = friction(actions[:, :T], actions[:, T:, 1], scale)
    realized = actions[:, :T, 0] - fee
    w = [2.0, 2.0, 12.0][j.rev]
    delta, myopic = backward(
        design(np.dstack((h, net, cost))), net.max(-1), realized, w
    )
    # The skill selector is fixed across all methods, including this ablation.
    event_h, p, event_cost = event_estimate(train, states, scale, j.seed, j.rev)
    chosen_cost = np.take_along_axis(event_cost, arms[..., None], -1)[..., 0]
    future = np.array([r["future"] for r in cal])
    event, _ = backward(
        design(np.dstack((event_h, p, chosen_cost))),
        p - 0.5 - chosen_cost,
        future - 0.5 - fee,
        w,
    )
    closed = {FULL: delta[n:], MYOPIC: myopic[n:], NO_EFFECT: event[n:]}
    diagnostic = {
        "scale": scale,
        "arms": ARMS,
        "calibration_pairs": n,
        "calibration_effect_rmse": float(
            np.sqrt(
                np.mean(
                    (effect[:n] - np.array([r["alternatives"] for r in cal])[..., 0])
                    ** 2
                )
            )
        ),
        "predicted_gain_sd": float(effect[n:].std()),
        "predicted_gain": effect[n:],
        "predicted_cost": cost[n:],
        "calibration_positive": int((realized > 0).sum()),
    }
    return closed, calibration, arms[n:], diagnostic


def timing_only(x, z, labels):
    """Offline analogue on logged events. It has no causal interpretation."""
    u = sim.old.payoff(labels)
    targets = u[:, :T] - u[:, T, None]
    both = np.concatenate((x, z))
    predicted = np.stack(
        [ridge(x[:, t], targets[:, t], both[:, t], 2.0) for t in range(T)], axis=1
    )
    full, myopic = backward(both, predicted, targets, 2.0)
    event, _ = backward(both, both[:, :, 1] - 0.5, labels.astype(float) - 0.5, 2.0)
    return {FULL: full[len(x) :], MYOPIC: myopic[len(x) :], NO_EFFECT: event[len(x) :]}


def controls(j, calibration, frozen):
    holder = []
    observable = [{"obs": r["obs"]} for r in calibration + frozen]
    online, react_online = sim.embed_online(j.run, observable, holder)
    layouts, blocked = v4.observe(frozen)
    logs = {}
    closed = {}
    for stream in ("cook", "meld"):
        x, y, _ = sim.features(j.run, stream, "train", holder)
        z, events, react = sim.features(j.run, stream, j.split, holder)
        n = len(events)
        if stream == "cook":
            z = torch.cat([z, online])
            react = np.vstack([react, react_online])
        mu = x.mean((0, 1))
        sd = x.std((0, 1)).clamp_min(1e-5)
        x, z = (x - mu) / sd, (z - mu) / sd
        enc, _ = sim.fit_belief(x, y, j.seed, sim.FULL, 0)
        b, target = enc(x), enc(z)
        delta = sim.margins(b, target, y, sim.FULL, 0)
        if stream == "cook":
            # The v4 policy is fixed to its original setting across v5 revisions.
            v4job = SimpleNamespace(k=j.k, rev=0, spec=j.spec, rng=j.rng)
            history, bias = v4.calibrate_policy(
                v4job, delta[n : n + len(calibration)], calibration, False
            )
        margins = {
            V4: v4.shifted(delta, history[-1]["offset"]),
            NEVER: np.full_like(delta, -1.0),
        }
        for method in sim.old.BASELINES:
            if method == "ReAct-Proactive":
                p = react
            elif method == "Fixed-Threshold":
                pos = x[torch.tensor(y)].mean(0)
                neg = x[torch.tensor(~y)].mean(0)
                p = torch.sigmoid(
                    (z - (pos + neg) / 2) @ (pos - neg) / len(pos) ** 0.5
                ).numpy()
            else:
                p = sim.old.fit(x, y, z, j.seed, method, set(), 0)
            margins[method] = p[:, None, :] - (0.5 + sim.CHARGES[None, :, None] / 2)
        if stream == "cook":
            closed = {m: d[-len(frozen) :].copy() for m, d in margins.items()}
            shifts = np.array([bias.get(name, 0.0) for name in layouts])
            closed[V4] += blocked[:, None, :] * shifts[:, None, None]
        margins.update(timing_only(b.numpy(), target[:n].numpy(), y))
        logs[stream] = {
            m: sim.offline(d[:n], events, j.seed)[0] for m, d in margins.items()
        }
    if holder:
        holder.clear()
        torch.cuda.empty_cache()
    return closed, {"logged_timing_only": logs, "v4_history": history, "v4_bias": bias}


def dual(closed, arms, net, seed, draws=256):
    """Project paired payoffs on one nested empirical tree for all policies.

    Each node contains the history of skill IDs and all nominal trigger bits.
    This makes every evaluated stopping rule adapted to the same filtration.
    Conditional centering enforces a martingale under the empirical law.
    """
    code = arms.astype(np.int64).copy()
    for i, margins in enumerate(closed.values(), start=1):
        code += (margins[:, sim.CENTRE] >= 0).astype(np.int64) << i
    rng = np.random.default_rng(seed)
    reward = np.zeros_like(net, dtype=float)
    value = np.zeros_like(reward)
    increments = np.zeros_like(reward)
    counts = []
    for t in reversed(range(T)):
        _, ids = np.unique(code[:, : t + 1], axis=0, return_inverse=True)
        counts.append(int(ids.max() + 1))
        for node in range(counts[-1]):
            rows = np.flatnonzero(ids == node)
            stop = net[rows, t].mean()
            reward[rows, t] = stop
            next_value = value[rows, t + 1]
            value[rows, t] = max(stop, next_value.mean())
            nested = rng.choice(next_value, size=(len(rows), draws), replace=True).mean(
                1
            )
            innovation = next_value - nested
            increments[rows, t + 1] = innovation - innovation.mean()
    upper = float((reward - increments.cumsum(1)).max(1).mean())
    exact = float(value[:, 0].mean())
    if upper + 1e-9 < exact:
        raise ArithmeticError("dual below empirical Snell envelope")
    return {"upper": upper, "exact": exact, "nodes": counts[::-1], "draws": draws}


def frontier(paths, times):
    """Integral of the best feasible gain, with abstention feasible everywhere."""
    chosen = paths[np.arange(len(times))[:, None], times]
    base = paths[:, T:, 1]
    if base.sum() == 0:
        raise ValueError("partner performed no measurable work")
    losses = np.maximum(0, base - chosen[:, :, 1]).sum(0) / base.sum()
    gains = chosen[:, :, 0].mean(0)
    budget = np.unique(np.r_[0.0, losses, 1.0])
    best = np.array([max(0.0, gains[losses <= x].max(initial=0.0)) for x in budget])
    return float(np.diff(budget) @ best[:-1]), {
        "loss": losses,
        "gain": gains,
        "budget": budget,
        "best": best,
    }


def evaluate(closed, frozen, arms, scale, seed):
    layouts, blocked = v4.observe(frozen)
    paths = np.array([r["actions"] for r in select(frozen, arms)])
    net = paths[..., 0] - friction(paths, paths[:, T:, 1], scale)
    tree = dual(closed, arms, net, seed)
    scores, observed, curves, local = {}, {}, {}, {}
    for name, margins in closed.items():
        if not np.isfinite(margins).all():
            raise ValueError("nonfinite stopping margin")
        times = sim.times(margins)
        act = times[:, sim.CENTRE]
        stats = v4.impacts(act, paths, blocked)
        rows = np.arange(len(act))
        primal = float(net[rows, act].mean())
        if primal > tree["exact"] + 1e-9:
            raise ArithmeticError("adapted policy exceeds empirical optimum")
        auc, curves[name] = frontier(paths, times)
        scores[name] = {
            "soup_gain": stats["soup_gain"],
            "autonomy": stats["autonomy"],
            "auc": auc,
            "dual_gap": tree["upper"] - primal,
        }
        mask = act < T
        taken = arms[rows[mask], act[mask]]
        observed[name] = dict(
            stats,
            net_gain=primal,
            actual_changed_trials=int((paths[rows, act, 2] > 0).sum()),
            skill_counts={k: int((taken == i).sum()) for i, k in enumerate(ARMS)},
            multiple_changes=int((paths[rows, act, 2] > 1).sum()),
            decision_index=act,
            changed_actions=paths[rows, act, 2],
            partner_work=paths[rows, act, 1],
            individual_gain=paths[rows, act, 0],
        )
        local[name] = {}
        for layout in np.unique(layouts):
            ix = layouts == layout
            local[name][str(layout)] = v4.impacts(act[ix], paths[ix], blocked[ix])
    return scores, {
        "paired": observed,
        "by_layout": local,
        "dual": tree,
        "frontier": curves,
        "charges": sim.CHARGES,
        "layout": layouts.tolist(),
        "seat": [r["seat"] for r in frozen],
        "first_decision_step": [10 * (r["start"] + 1) for r in frozen],
        "skill_choice": arms,
        "paired_columns": ["soup_difference", "partner_work", "action_changes"],
        "potential_outcomes": [r["alternatives"] for r in frozen],
        "reference_soups": [r["soups"] for r in frozen],
        "reference_work": [r["work"] for r in frozen],
        "trial_rng": [r["seed"] for r in frozen],
    }


def panel(j):
    train, cal, frozen = collect(j)
    learned, calibration, arms, diagnostic = stop_rules(j, train, cal, frozen)
    controls_only, logs = controls(j, calibration, frozen)
    closed = {**learned, **controls_only}
    scores, details = evaluate(
        closed, frozen, arms, diagnostic["scale"], j.rng("nested-v5")
    )
    held_gain = np.array(details["potential_outcomes"])[..., 0]
    diagnostic["held_gain_rmse"] = float(
        np.sqrt(np.mean((held_gain - diagnostic["predicted_gain"]) ** 2))
    )
    diagnostic["zero_prediction_rmse"] = float(np.sqrt(np.mean(held_gain**2)))
    details.update(
        logs,
        effect_estimation=diagnostic,
        trial_counts={
            "fit": len(train),
            "calibration": len(cal),
            "evaluation": len(frozen),
            "episodes_per_trial": 1 + T * len(ARMS),
        },
    )
    full = details["paired"][FULL]
    active = {
        "matched_counterfactuals": len(details["by_layout"][FULL]) == len(cook.LAYOUTS)
        and all(
            {r["seat"] for r in frozen if layout in r["obs"][0]} == {0, 1}
            for layout in cook.LAYOUTS
        ),
        "multi_step_recovery": full["multiple_changes"] > 0
        and full["deadlock_substitutions"] > 0,
        "paired_estimator": diagnostic["predicted_gain_sd"] > 1e-8
        and diagnostic["calibration_positive"] > 0,
        "continuation": bool(
            np.any(learned[MYOPIC][:, sim.CENTRE] - learned[FULL][:, sim.CENTRE] > 1e-8)
        ),
        "nested_dual": all(s["dual_gap"] >= -1e-9 for s in scores.values()),
    }
    errors = [] if full["soup_gain"] > 0 else ["no positive paired delivery gain"]
    return result(scores, active, details, constraints=errors)
