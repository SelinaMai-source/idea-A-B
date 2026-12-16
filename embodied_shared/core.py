"""Paired statistics, reproducible streams and atomic experiment records."""

import os, json, random
from pathlib import Path
import numpy as np
import torch
from .data import features

SEEDS = [42, 123, 2026]
T975 = 4.302652729696142


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def atomic(path, value):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    os.replace(tmp, path)


def stats(x):
    a = np.asarray(x, dtype=float)
    assert a.shape == (3,) and np.isfinite(a).all()
    return dict(mean=float(a.mean()), std=float(a.std(ddof=1)))


def paired(x, y, sign):
    delta = sign * (np.array(x) - np.array(y))
    s = stats(delta)
    h = T975 * s["std"] / np.sqrt(3)
    return {
        **s,
        "differences": delta.tolist(),
        "ci": [s["mean"] - h, s["mean"] + h],
        "wins": bool((delta > 0).all() and s["mean"] > h),
    }


def summarize(rows):
    assert len(rows) == 3 and all(r.keys() == rows[0].keys() for r in rows)
    return {k: stats([r[k] for r in rows]) for k in rows[0]}


def normal(p):
    p = np.maximum(p, 1e-12)
    return p / p.sum(-1, keepdims=True)


def softmax(x):
    return normal(np.exp(x - x.max(-1, keepdims=True)))


def entropy(p):
    return -(p * np.log(np.maximum(p, 1e-12))).sum(-1)


def stream(split, seed, kind="full"):
    x, p, y, groups = features(kind, split)
    idx = np.random.default_rng(seed).permutation(len(x))
    return x[idx], p[idx], y[idx], groups[idx]


def task_context(split, seed):
    x, p, y, ids = stream(split, seed)
    p = normal(p[:, :7])
    return dict(
        x=x,
        p=p,
        y=y,
        confidence=p.max(1),
        uncertainty=entropy(p) / np.log(7),
        seed=seed,
        ids=ids,
    )


def scores_to_tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


class Adapter(torch.nn.Module):
    """Low-rank residual on a fixed policy projection. Re-evaluate after every update."""

    def __init__(self, width, n, rank=2):
        super().__init__()
        self.down = torch.nn.Linear(width, rank, bias=False)
        self.up = torch.nn.Linear(rank, n, bias=False)
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, x, reference):
        return self.up(self.down(x)) + reference
