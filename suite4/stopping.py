"""Calibrate a recursive continuation offset using separate paired intervention trials."""

import re

import numpy as np
import torch

from suite3 import stop as sim

from .core import mean, result

# Decode only the visible ten-frame summary produced by suite3.stop.play.
# The last eligible window can also be a timeout without a blockage.
WINDOW = re.compile(
    r"Kitchen (\w+)\. In 10 frames the pair attempted (\d+) moves, occupied "
    r"(\d+) joint positions, held (\d+) item configurations and scored ([^ ]+)\. Now"
)


def observe(traces):
    layouts = []
    blocked = np.zeros((len(traces), sim.T), dtype=bool)
    for i, row in enumerate(traces):
        if len(row["obs"]) != sim.T:
            raise ValueError("invalid decision horizon")
        for t, text in enumerate(row["obs"]):
            match = WINDOW.match(text)
            if not match:
                raise ValueError("unexpected kitchen observation")
            layout, moves, cells, items, reward = match.groups()
            if t == 0:
                layouts.append(layout)
            elif layout != layouts[i]:
                raise ValueError("layout changed mid-episode")
            blocked[i, t] = (
                int(moves) >= 4
                and int(cells) <= 2
                and int(items) == 1
                and float(reward) == 0
            )
    return np.asarray(layouts), blocked


def calibrate(margins, layouts, blocked, quantile):
    """Estimate one bias per layout from completed calibration episodes only.

    Each blocked episode contributes its largest blocked-window margin. The
    unshifted Snell boundary is the reference so the persistent cost remains
    effective after calibration. No intervention outcomes enter the quantile.
    """
    if margins.shape != blocked.shape or not np.isfinite(margins).all():
        raise ValueError("invalid calibration margins")
    best = np.where(blocked, margins, -np.inf).max(axis=1)
    offsets = {}
    for name in np.unique(layouts):
        values = best[(layouts == name) & np.isfinite(best)]
        if len(values):
            offsets[str(name)] = max(0.0, -float(np.quantile(values, quantile)))
    return offsets


def closed_times(margins, layouts, blocked, bias):
    # A time-t decision is unaffected by any later observations.
    shifts = np.asarray([bias.get(name, 0.0) for name in layouts])
    return sim.times(margins + blocked * shifts[:, None])


def impacts(a, paths, blocked=None):
    values = paths[np.arange(len(a)), a]
    before = paths[:, sim.T, 1]
    loss = np.maximum(0, before - values[:, 1])
    decisions = a < sim.T
    at_block = np.zeros(len(a), dtype=bool)
    if blocked is not None:
        at_block[decisions] = blocked[np.flatnonzero(decisions), a[decisions]]
    return {
        "pairs": len(a),
        "triggered": int(decisions.sum()),
        "substitutions": int(values[:, 2].sum()),
        "deadlock_triggers": int(at_block.sum()),
        "deadlock_substitutions": int(values[at_block, 2].sum()),
        "soup_gain": float(values[:, 0].mean()),
        "temporary": float(values[:, 2].mean()),
        "persistent": float(loss.sum() / max(1, before.sum())),
        "autonomy": float(1 - loss.sum() / max(1, before.sum())),
        "changed": int(values[:, 2].sum()),
    }


def adjust(current, prior, effect, rev, omit):
    retained = [0.8, 0.94, 0.94][rev] * prior + (0 if omit else effect["persistent"])
    short = 0.025 * effect["temporary"]
    target = short + [0.22, 0.22, 0.4][rev] * retained - 0.08 * effect["soup_gain"]
    return float(np.clip(0.5 * current + 0.5 * target, -0.6, 0.6)), retained


def shifted(delta, offset):
    # Interpolate adjacent charge columns of the fitted stopping frontier.
    position = np.interp(sim.CHARGES + offset, sim.CHARGES, np.arange(len(sim.CHARGES)))
    lo = position.astype(int)
    hi = np.minimum(lo + 1, len(sim.CHARGES) - 1)
    return delta[:, lo] + (delta[:, hi] - delta[:, lo]) * (position - lo)[None, :, None]


def calibrate_policy(j, delta, traces, omit):
    layouts, blocked = observe(traces)
    paths = np.asarray([r["actions"] for r in traces])
    bias = calibrate(
        delta[:, sim.CENTRE], layouts, blocked, j.spec["deadlock_quantile"]
    )
    # Distribute each layout across generations, independently of outcomes.
    order = np.random.default_rng(j.rng("calibration-order")).permutation(len(traces))
    offset = state = 0.0
    history = []
    for idx in np.array_split(order, j.k):
        margins = shifted(delta[idx], offset)[:, sim.CENTRE]
        choices = closed_times(margins, layouts[idx], blocked[idx], bias)
        effects = impacts(choices, paths[idx], blocked[idx])
        offset, state = adjust(offset, state, effects, j.rev, omit)
        history.append(dict(effects, offset=offset, retained=state))
    return history, bias


def panel(j):
    spec = j.spec
    full = spec["full"]
    methods = [full, *spec["controls"], *spec["ablations"]]
    holder = []
    history = {}
    raw = {m: {} for m in methods}
    closed = {}
    calibration = sim.trials(j.run, j.seed, "calibration")
    frozen = sim.trials(j.run, j.seed, j.split)
    x_online, react_online = sim.embed_online(j.run, calibration + frozen, holder)
    layouts, blocked = observe(frozen)
    biases = {}
    actual = np.asarray([r["actions"] for r in frozen])
    for stream in ("cook", "meld"):
        x, y, _ = sim.features(j.run, stream, "train", holder)
        z, events, react = sim.features(j.run, stream, j.split, holder)
        if stream == "cook":
            z = torch.cat([z, x_online])
            react = np.vstack([react, react_online])
        mu = x.mean((0, 1))
        sd = x.std((0, 1)).clamp_min(1e-5)
        x, z = (x - mu) / sd, (z - mu) / sd
        for m in methods:
            if m in (full, "No-Permanent-Impact", sim.FULL):
                enc, _temp = sim.fit_belief(x, y, j.seed, sim.FULL, 0)
                b = enc(x)
                target = enc(z)
                delta = sim.margins(b, target, y, sim.FULL, 0)
                if m != sim.FULL:
                    if stream == "cook":
                        fit = delta[len(events) : len(events) + len(calibration)]
                        history[m], biases[m] = calibrate_policy(
                            j, fit, calibration, m == "No-Permanent-Impact"
                        )
                    delta = shifted(delta, history[m][-1]["offset"])
            else:
                if m == "ReAct-Proactive":
                    p = react
                elif m == "Fixed-Threshold":
                    pos = x[torch.tensor(y)].mean(0)
                    neg = x[torch.tensor(~y)].mean(0)
                    p = torch.sigmoid(
                        (z - (pos + neg) / 2) @ (pos - neg) / len(pos) ** 0.5
                    ).numpy()
                else:
                    p = sim.old.fit(x, y, z, j.seed, m, set(), 0)
                delta = p[:, None, :] - (0.5 + sim.CHARGES[None, :, None] / 2)
            raw[m][stream] = sim.offline(delta[: len(events)], events, j.seed)[0]
            if stream == "cook":
                actions = closed_times(
                    delta[-len(frozen) :, sim.CENTRE],
                    layouts,
                    blocked,
                    biases.get(m, {}),
                )
                closed[m] = impacts(actions, actual, blocked)
    holder.clear()
    torch.cuda.empty_cache()
    scores = {}
    for m in methods:
        values = mean(list(raw[m].values()))
        values.update(closed[m])
        values["timing_utility"] = values["utility"]
        values["utility"] += (
            values["soup_gain"]
            - 0.025 * values["temporary"]
            - 0.22 * values["persistent"]
        )
        scores[m] = values
    h = history[full]
    return result(
        scores,
        {
            "temporary": any(a["changed"] for a in h),
            "persistent": any(a["retained"] > 0 for a in h),
            "boundary_updates": len({a["offset"] for a in h}) > 1,
            "closed_loop_recovery": closed[full]["deadlock_substitutions"] > 0,
            "nested_dual": all(v["dual_gap"] >= -1e-8 for v in scores.values()),
        },
        {
            "calibration": history,
            "deadlock_bias": biases,
            "logs": raw,
            "paired": closed,
        },
    )
