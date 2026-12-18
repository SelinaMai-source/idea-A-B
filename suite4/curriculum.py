import copy
from importlib import import_module

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from realv2.panel.common import restore, save, seed_all

from .core import result
from .worlds import agent

env = import_module("13_META_EXP_RSI.env_data")
method = import_module("13_META_EXP_RSI.method")
base = import_module("13_META_EXP_RSI.baseline")


def grid(name):
    return int(name.startswith("MiniGrid"))


def network():
    return nn.ModuleList(
        [
            nn.Sequential(nn.Linear(d, 96), nn.ReLU(), nn.Linear(96, o))
            for d, o in [(env.DIM, 6), (153, 3)]
        ]
    )


def panel(j):
    n = len(env.TRAIN)

    def propose():
        with agent(j) as actor:
            return [
                actor.choose(
                    "Select a training layout to improve navigation and teamwork at curriculum stage "
                    + str(k),
                    env.TRAIN,
                )
                for k in range(j.k)
            ]

    probs = (
        np.bincount(j.cached(j.common / "proposals.json", propose), minlength=n).astype(
            float
        )
        + 0.1
    )
    labels = base.methods()
    scores = {}
    details = {}
    for name in labels:
        seed_all(j.seed)
        model = network()
        anti = copy.deepcopy(model)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        alt = torch.optim.AdamW(anti.parameters(), lr=0.003)
        sel = method.Selector(n, j.rev)

        def test(sets, rep, model):
            vals = []
            for task in sets:
                for i in range(rep):
                    vals.append(
                        env.rollout(j, task, model[grid(task)], j.rng(task, i))[0]
                    )
            return float(np.mean(vals))

        start = test(env.VALID, 3, model)
        last = start
        records = []
        total = 0.0
        checkpoint = j.folder / name / "training.pt"
        if checkpoint.exists():
            d = restore(checkpoint)
            for obj, k in [(model, "net"), (anti, "anti"), (opt, "opt"), (alt, "alt")]:
                obj.load_state_dict(d[k])
            records = d["records"]
            total = d["total"]
            last = d["last"]
            for k, v in d["selector"].items():
                setattr(sel, k, np.array(v) if isinstance(v, list) else v)
        for k in range(len(records), j.k):
            dist = sel.distribution(name, probs)
            rng = np.random.default_rng(j.rng("choose", k))
            i = int(rng.choice(n, p=dist))
            task = env.TRAIN[i]
            steps = 0
            regret = 0.0
            errors = []
            repeats = 4 if j.split == "dev" else 12
            for rep in range(repeats):
                s = j.rng("fit", k, rep)
                _, count, x, y = env.rollout(j, task, model[grid(task)], s, True)
                steps += count
                for network_, optimizer, epochs in [(model, opt, 2), (anti, alt, 4)]:
                    for _ in range(epochs):
                        loss = F.cross_entropy(
                            network_[grid(task)](torch.tensor(np.array(x))),
                            torch.tensor(y),
                        )
                        if network_ is model:
                            errors.append(float(loss.detach()))
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                if name == "PAIRED":
                    a = env.rollout(j, task, anti[grid(task)], s)[0]
                    b = env.rollout(j, task, model[grid(task)], s)[0]
                    regret += a - b
            cost = (
                1
                + steps / (400 * repeats)
                + 0.5 * int(bool(records) and records[-1]["task"] != task)
            )
            total += cost * repeats
            value = test(env.VALID, 3, model)
            sel.update(i, value - last, np.mean(errors), regret / repeats, cost, name)
            records.append(
                {
                    "k": k,
                    "task": task,
                    "steps": steps,
                    "cost": cost,
                    "probabilities": dist.tolist(),
                    "gain": value - last,
                    "pressure": sel.pressure,
                }
            )
            last = value
            save(
                checkpoint,
                {
                    "net": model.state_dict(),
                    "anti": anti.state_dict(),
                    "opt": opt.state_dict(),
                    "alt": alt.state_dict(),
                    "last": last,
                    "total": total,
                    "records": records,
                    "selector": {
                        key: v.tolist() if isinstance(v, np.ndarray) else v
                        for key, v in vars(sel).items()
                    },
                },
            )
        rep = 8 if j.split == "dev" else 32
        target = env.DEV if j.split == "dev" else env.TRANSFER
        final = test(target, rep, model)
        # Evaluate the pretraining snapshot only after the selection sequence is complete.
        seed_all(j.seed)
        model = network()
        initial = test(target, rep, model)
        scores[name] = {
            "gain_per_budget": (final - initial) / total,
            "success": final,
            "reset_cost": total,
        }
        details[name] = {"initial": initial, "history": records}
    h = details[labels[0]]["history"]
    return result(
        scores,
        {
            "outer_updates": len(h) == j.k,
            "reset_penalty": any(r["cost"] > 1 for r in h),
            "held_out": not set(env.TRAIN + env.VALID + env.DEV) & set(env.TRANSFER),
            "curriculum_changes": any(
                not np.allclose(h[0]["probabilities"], r["probabilities"]) for r in h
            ),
        },
        details,
    )
