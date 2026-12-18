import copy
from importlib import import_module

import numpy as np
import torch
from torch.distributions import Categorical

from realv2.panel.common import restore, save, seed_all
from realv2.panel.kitchen import DIM
from suite3 import risk
from suite3.stop import cook

from .core import mean, result
from .worlds import kitchen

env = import_module("14_REGIME_RSI.env_data")
detector = import_module("14_REGIME_RSI.method")
baseline = import_module("14_REGIME_RSI.baseline")


def control_rollout(world, policy, seed, level, training):
    rng = np.random.default_rng(seed)
    x = world.reset(seed)
    score = cost = 0.0
    batch = []
    signals = []
    while True:
        with torch.no_grad():
            a, lp, raw = risk.policy(policy, x, greedy=not training)
        y, r, c, end, timeout = world.step(a)
        noisy = r - float(rng.random() < level)
        signals.append([noisy, float((x - y).norm()), c])
        batch.append((x, a, raw, lp, noisy, c))
        score += r
        cost += c
        if end or timeout:
            break
        x = y
    z = np.mean(signals, 0) * [10.0, 0.2, 2.0]
    return batch, z, float(np.tanh(score / 10)), float(cost / 25.0)


def partner_rollout(kit, partners, partner, policy, seed, train):
    rng = np.random.default_rng(seed)
    sim = cook.OvercookedEnv.from_mdp(kit.mdp, horizon=400, info_level=0)
    batch = []
    signals = []
    points = 0
    for t in range(400):
        x = torch.tensor(kit.describe(sim.state, 0)[0])
        with torch.no_grad():
            dist = Categorical(logits=policy(x))
            a = dist.sample() if train else dist.probs.argmax()
            log = dist.log_prob(a)
        other = cook.sample(
            partners[partner](cook.human_input(kit, sim.state, 1)), rng.random()
        )
        _, r, _, info = sim.step(
            (cook.Action.ALL_ACTIONS[int(a)], cook.Action.ALL_ACTIONS[other])
        )
        points += r
        batch.append((x, a, a, log, r + 0.1 * sum(info["shaped_r_by_agent"]), 0.0))
        signals.append([other == 4, other == 5, other in (0, 1)])
    return batch, np.mean(signals, 0) * 12, float(points / 20), float(points == 0)


def improve(net, critic, batch, frac, ewc, anchor, importance, physical, dual):
    x, _a, raw, old, r, c = zip(*batch)
    x = torch.stack(x)
    raw = torch.stack(raw)
    old = torch.stack(old)
    rewards = np.array(r) - dual * np.array(c)
    running = 0.0
    values = []
    for y in rewards[::-1]:
        running = y + 0.99 * running
        values.append(running)
    values = torch.tensor(values[::-1], dtype=torch.float)
    adv = values - critic(x).detach().flatten()
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-5)
    opt = torch.optim.Adam([*net.parameters(), *critic.parameters()], lr=0.0005 * frac)
    for _ in range(6):
        lp = (
            risk.policy(net, x, raw=raw)[1]
            if physical
            else Categorical(logits=net(x)).log_prob(raw)
        )
        r = (lp - old).clamp(-12, 12).exp()
        loss = (
            -torch.minimum(r * adv, r.clamp(0.8, 1.2) * adv).mean()
            + 0.5 * (critic(x).flatten() - values).square().mean()
        )
        if ewc:
            loss = loss + 300 * sum(
                (w * (p - a).square()).sum()
                for p, a, w in zip(net.parameters(), anchor, importance)
            )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    # Empirical diagonal score curvature, evaluated on individual actions.
    if ewc:
        for i in range(0, len(x), max(1, len(x) // 16)):
            ll = (
                risk.policy(net, x[i], raw=raw[i])[1]
                if physical
                else Categorical(logits=net(x[i])).log_prob(raw[i])
            )
            for w, g in zip(
                importance, torch.autograd.grad(ll, list(net.parameters()))
            ):
                w.add_(g.square() / 16)
    return max(0.0, dual + 0.01 * (sum(c) - 25)) if physical else 0.0


def study(j, name, physical, world, kit, partners):
    seed_all(j.seed)
    n = world.n if physical else DIM
    actor = risk.network(n, world.m * 2 if physical else 6)
    critic = risk.network(n, 1)
    policy = {0: (actor, critic, 0.1)}
    curvature = [torch.zeros_like(x) for x in actor.parameters()]
    anchor = [p.detach().clone() for p in actor.parameters()]
    model = detector.RunLength(3, [0.15, 0.3, 0.15][j.rev])
    centres = []
    current = 0
    events = []
    revisited = False

    def rollout(net, k, regime, training, label):
        seed = j.rng("physical" if physical else "partners", k, label)
        if physical:
            world.gain = [1.0, 0.55, 1.55][regime]
            return control_rollout(world, net, seed, [0.0, 0.4, 0.2][regime], training)
        return partner_rollout(kit, partners, regime, net, seed, training)

    checkpoint = j.folder / name / f"{physical}.pt"
    if checkpoint.exists():
        snap = restore(checkpoint)
        events, current, revisited = snap["events"], snap["current"], snap["revisited"]
        curvature, anchor = snap["curvature"], snap["anchor"]
        centres = [np.asarray(x) for x in snap["centres"]]
        for attr, x in snap["posterior"].items():
            setattr(model, attr, np.asarray(x))
        for key, (a, b, dual) in snap["policies"].items():
            net = copy.deepcopy(actor)
            value = copy.deepcopy(critic)
            net.load_state_dict(a)
            value.load_state_dict(b)
            policy[key] = (net, value, dual)
        torch.random.set_rng_state(snap["rng"])
    for k in range(len(events), j.k):
        segment = (0, 1, 0, 2, 1, 0)[k % 6]
        net, value, dual = policy[current]
        _, signal, _, _ = rollout(net, k, segment, False, "observe")
        prob, entropy = model.update(signal)
        if not centres:
            centres.append(signal.copy())
        key, scale = detector.route(signal, centres, current, prob, entropy, j.rev)
        if name == "No-Changepoint-Gate":
            # Keep fractional adaptation but suppress regime routing.
            key = 0
        elif name != baseline.methods()[0]:
            key = 0
            scale = 1.0
        new = key == len(centres)
        if new:
            centres.append(signal.copy())
            policy[key] = copy.deepcopy(policy[current])
        elif key != current:
            revisited = True
        current = key
        centres[key] = 0.8 * centres[key] + 0.2 * signal
        net, value, dual = policy[key]
        old = copy.deepcopy(policy[key])
        before = rollout(net, k, segment, False, "selection")[2]
        for n in range(3 if j.split == "dev" else 10):
            batch, _, _, _ = rollout(net, k, segment, True, ("fit", n))
            dual = improve(
                net,
                value,
                batch,
                scale,
                name == "EWC-RL",
                anchor,
                curvature,
                physical,
                dual,
            )
        after = rollout(net, k, segment, False, "selection")[2]
        if name == "Greedy RSI" and after < before:
            policy[key] = old
        else:
            policy[key] = (net, value, dual)
        if k == 0:
            anchor = [p.detach().clone() for p in net.parameters()]
        _, _, post, cost = rollout(policy[key][0], k, segment, False, "evaluation")
        _, _, retained, _ = rollout(policy[0][0], k, 0, False, "retention")
        events.append(
            {
                "segment": segment,
                "selected": key,
                "change": prob,
                "uncertainty": entropy,
                "fraction": scale,
                "retention": retained,
                "post_shift": post,
                "risk": cost,
            }
        )
        save(
            checkpoint,
            {
                "events": events,
                "current": current,
                "revisited": revisited,
                "curvature": curvature,
                "anchor": anchor,
                "centres": [x.tolist() for x in centres],
                "posterior": {
                    key: getattr(model, key).tolist()
                    for key in ("probs", "means", "precision")
                },
                "policies": {
                    key: (a.state_dict(), b.state_dict(), float(dual))
                    for key, (a, b, dual) in policy.items()
                },
                "rng": torch.random.get_rng_state(),
            },
        )
    return {"events": events, "recalled": revisited, "regimes": len(centres)}


def panel(j):
    world = env.Dynamics()
    try:
        kit, first = kitchen(j, "cramped_room")
        partners = [
            first,
            kitchen(j, "cramped_room", 1)[1],
            kitchen(j, "cramped_room", 2)[1],
        ]
        scores = {}
        logs = {}
        for name in baseline.methods():
            rows = [
                j.cached(
                    j.folder / name / f"{domain}.json",
                    lambda name=name, domain=domain: study(
                        j, name, domain, world, kit, partners
                    ),
                )
                for domain in (True, False)
            ]
            logs[name] = rows
            scores[name] = mean(
                [
                    {k: r[k] for k in j.spec["metrics"]}
                    for d in rows
                    for r in d["events"][1:]
                ]
            )
    finally:
        world.close()
    full = logs[baseline.methods()[0]]
    return result(
        scores,
        {
            "posterior": all(
                np.ptp([e["change"] for e in z["events"]]) > 0 for z in full
            ),
            "switching": any(d["regimes"] > 1 for d in full),
            "throttling": any(v["fraction"] < 1 for d in full for v in d["events"]),
            "recall": any(z["recalled"] for z in full),
        },
        logs,
    )
