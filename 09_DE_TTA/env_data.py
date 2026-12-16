"""Source-only training. All online decisions use predictions before adaptation."""

import numpy as np
import torch
from torch import nn
from embodied_shared.data import features
from functools import lru_cache


class Evidence(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.projection = nn.Linear(width, 7)

    def forward(self, x):
        return nn.functional.softplus(self.projection(self.norm(x))) + 1


def inputs(kind, split):
    x, p, y, g = features(kind, split)
    compact = x.reshape(len(x), 128, -1).mean(-1)
    return (
        torch.tensor(np.c_[compact, np.log(p + 1e-6)], dtype=torch.float32),
        torch.tensor(y),
        g,
    )


@lru_cache(maxsize=3)
def source(seed, epochs):
    torch.manual_seed(seed)
    x, y, _ = inputs("meld", "train")
    model = Evidence(x.size(1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.015)
    for _ in range(epochs):
        for idx in torch.randperm(len(x)).split(64):
            a = model(x[idx])
            loss = (
                a.sum(1).digamma() - a[torch.arange(len(idx)), y[idx]].digamma()
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.projection.requires_grad_(False)
    fisher = [torch.zeros_like(v) for v in model.norm.parameters()]
    for i in range(128):
        a = model(x[i])
        grad = torch.autograd.grad(
            a[y[i]].log() - a.sum().log(), tuple(model.norm.parameters())
        )
        for f, v in zip(fisher, grad):
            f.add_(v.square() / 128)
    return model, fisher, model(x).detach()


def build(seed, split, hard, params):
    x, y, g = inputs("meld_mask" if hard else "meld", split)
    model, fisher, alpha = source(seed, params["epochs"])
    return dict(x=x, y=y, group=g, model=model, fisher=fisher, alpha=alpha)


def evaluate(p, y, updates):
    truth = y.numpy()
    pred = p.argmax(1)
    f1 = [
        2
        * ((truth == c) & (pred == c)).sum()
        / max(1, (truth == c).sum() + (pred == c).sum())
        for c in range(7)
    ]
    bins = np.minimum((p.max(1) * 10).astype(int), 9)
    ece = sum(
        abs(((pred == truth) - p.max(1))[bins == b].sum()) for b in range(10)
    ) / len(y)
    return dict(
        macro_f1=np.mean(f1),
        ece=ece,
        collapse_rate=np.mean(
            [
                np.bincount(chunk).max() >= 0.9 * len(chunk)
                for chunk in np.array_split(pred, min(8, len(pred)))
            ]
        ),
        updates=updates,
    )
