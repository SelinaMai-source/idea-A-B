import torch
import numpy as np
from embodied_shared.core import Adapter, scores_to_tensor
from .env_data import evaluate


def heads(tr, c):
    """Saturated least squares Q, smoothed categorical propensities, held-out residuals."""
    y = tr["reward"][:, None] * c["gamma"] ** np.maximum(
        0, tr["end"][:, None] - np.arange(c["horizon"])
    )
    risk, a = tr["critical"], tr["a"]
    q = np.zeros((2, 2))
    b = np.zeros_like(q)
    dr = np.zeros_like(q)
    smooth = c.get("smoothing", 1.0)
    first = np.arange(len(a))[:, None] % 2 == 0
    for s in range(2):
        mask = (risk == s) & tr["valid"]
        for act in range(2):
            fit = mask & first & (a == act)
            q[s, act] = y[fit].mean() if fit.any() else 0
            b[s, act] = (fit.sum() + smooth) / ((mask & first).sum() + 2 * smooth)
            held = mask & ~first
            dr[s, act] = (
                q[s, act] + (((a == act) * (y - q[s, act]))[held]).mean() / b[s, act]
            )
    return q, b, dr


def attribution(v, q, b, target, cap):
    return v - q - np.minimum(1 / b, cap) * (target - q)


def locate(e, c, est, corrected, ablated, seed):
    q, b, dr = est
    s = e["critical"]
    a = e["a"]
    ref = np.random.default_rng(seed).integers(2, size=(*s.shape, c["samples"]))
    v = q[s[:, :, None], ref].mean(-1)
    actual = q[s, a]
    target = e["reward"][:, None] * c["gamma"] ** np.maximum(
        0, e["end"][:, None] - np.arange(c["horizon"])
    )
    score = attribution(v, actual, b[s, a], target, c["clip"])
    if corrected:
        score = dr[s[:, :, None], ref].mean(-1) - dr[s, a]
    if ablated:
        score = v - actual
    return np.where(e["valid"], score, -np.inf).argmax(1)


def run(d, c, corrected, ablated):
    tr = d["train"]
    ev = d["ev"]
    est = heads(tr, c)
    train_step, chosen = [
        locate(e, c, est, corrected, ablated, d["seed"]) for e in (tr, ev)
    ]
    adapter = Adapter(3, 2)
    opt = torch.optim.Adam(adapter.parameters(), lr=0.01)
    memory = {}
    for i, t in enumerate(train_step):
        if tr["reward"][i] >= 0:
            continue
        s, a = tr["critical"][i, t], tr["a"][i, t]
        idx = 2 * s + a
        memory[(s, a)] = d["memory"][idx]
        alternative = int(np.argmax(est[0][s] + 0.1 * d["reflection"][idx]))
        if alternative == a:
            continue
        ref = scores_to_tensor(np.log(d["reflection"][idx] + 1e-6))
        logits = adapter(scores_to_tensor(tr["x"][i, t]), ref)
        gain = (logits - ref)[alternative] - (logits - ref)[a]
        loss = -torch.nn.functional.logsigmoid(c["beta"] * gain)
        opt.zero_grad()
        loss.backward()
        opt.step()
    rows = np.arange(len(chosen))
    s = ev["critical"][rows, chosen]
    a = ev["a"][rows, chosen]
    ref = scores_to_tensor(np.log(d["reflection"][2 * s + a] + 1e-6))
    updated = adapter(scores_to_tensor(ev["x"][rows, chosen]), ref).softmax(1)
    return evaluate(d, chosen, updated[:, 0].detach().numpy())
