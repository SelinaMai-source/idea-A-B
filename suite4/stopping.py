"""Calibrate a recursive continuation offset using separate paired intervention trials."""

import numpy as np
import torch

from suite3 import stop as sim

from .core import mean, result


def impacts(a, paths):
    values = paths[np.arange(len(a)), a]
    before = paths[:, sim.T, 1]
    loss = np.maximum(0, before - values[:, 1])
    return {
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
    paths = np.asarray([r["actions"] for r in calibration])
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
                offset = state = 0.0
                if m != sim.FULL:
                    if stream == "cook":
                        history[m] = []
                        for idx in np.array_split(np.arange(len(paths)), j.k):
                            # Update the intervention charge on the conditional stopping frontier.
                            column = int(np.argmin(abs(sim.CHARGES - offset)))
                            choices = sim.times(delta[len(events) + idx, column])
                            effects = impacts(choices, paths[idx])
                            offset, state = adjust(
                                offset,
                                state,
                                effects,
                                j.rev,
                                m == "No-Permanent-Impact",
                            )
                            history[m].append(
                                dict(effects, offset=offset, retained=state)
                            )
                    else:
                        offset = history[m][-1]["offset"]
                    # Interpolate the continuation values estimated for neighboring charges.
                    position = np.clip(
                        np.interp(
                            sim.CHARGES + offset,
                            sim.CHARGES,
                            np.arange(len(sim.CHARGES)),
                        ),
                        0,
                        len(sim.CHARGES) - 1,
                    )
                    lo = position.astype(int)
                    hi = np.minimum(lo + 1, len(sim.CHARGES) - 1)
                    delta = (
                        delta[:, lo]
                        + (delta[:, hi] - delta[:, lo]) * (position - lo)[None, :, None]
                    )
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
                actions = sim.times(delta[-len(frozen) :, sim.CENTRE])
                closed[m] = impacts(actions, actual)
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
            "nested_dual": all(v["dual_gap"] >= -1e-8 for v in scores.values()),
        },
        {"calibration": history, "logs": raw, "paired": closed},
    )
