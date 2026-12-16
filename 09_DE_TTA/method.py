from copy import deepcopy
import torch
from .env_data import evaluate


def uncertainty(alpha):
    strength = alpha.sum(-1, keepdim=True)
    p = alpha / strength
    ale = (p * ((strength + 1).digamma() - (alpha + 1).digamma())).sum(-1)
    return ale, -(p * p.log()).sum(-1) - ale


def filter_alpha(previous, current, gamma, corrected):
    if corrected:
        return 1 + gamma * (previous - 1) + (current - 1)
    return gamma * previous + (1 - gamma) * current


def anchor(model, d):
    return sum(
        (f * (v - w.detach()).square()).sum()
        for f, v, w in zip(
            d["fisher"], model.norm.parameters(), d["model"].norm.parameters()
        )
    )


def run(d, c, corrected, ablated):
    model = deepcopy(d["model"])
    opt = torch.optim.Adam(model.norm.parameters(), lr=c["adapt_lr"])
    ale, epi = uncertainty(d["alpha"])
    hi = epi.quantile(0.6)
    lo = ale.quantile(c["ale_q"])
    predictions = []
    previous = None
    updates = 0
    for start in range(0, len(d["x"]), c["batch"]):
        a = model(d["x"][start : start + c["batch"]])
        u, v = uncertainty(a.detach())
        keep = (v > hi) & (u < lo)
        if ablated:
            keep[:] = True
        for j, row in enumerate(a.detach()):
            t = start + j
            if (
                previous is not None
                and d["group"][t] == d["group"][t - 1]
                and not keep[j]
            ):
                row = filter_alpha(previous, row, c["gamma"], corrected)
            previous = row
            predictions.append(row / row.sum())
        if keep.any():
            selected = a[keep]
            loss = (
                selected.sum(-1).digamma() - selected.max(-1).values.digamma()
            ).mean() + c["anchor"] * anchor(model, d)
            opt.zero_grad()
            loss.backward()
            opt.step()
            updates += 1
    return evaluate(torch.stack(predictions).numpy(), d["y"], updates)
