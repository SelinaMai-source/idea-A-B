import torch
from torch import nn
from embodied_shared.core import Adapter
from .env_data import evaluate


def huber(residual, scale, delta):
    return (delta * scale.clamp_min(1e-5) / residual.abs().clamp_min(1e-8)).clamp_max(
        1.0
    )


def critic(x, r, c, ablated):
    levels = (torch.arange(20) + 0.5) / 20
    heads = nn.ModuleList(
        [
            nn.Sequential(nn.Linear(x.size(1), 16), nn.Tanh(), nn.Linear(16, 40))
            for _ in range(3)
        ]
    )
    opt = torch.optim.Adam(heads.parameters(), lr=0.025)
    boot = torch.randint(len(x), (len(heads), len(x)))
    for step in range(c["steps"]):
        z = torch.stack([head(x).reshape(len(x), 2, -1) for head in heads])
        means = z.detach().mean(-1)
        scale = (z.detach().var(-1).mean(0) + means.var(0) + 1e-4).sqrt()
        gate = huber(means.mean(0) - r, scale, c["delta"])
        if ablated or step < 10:
            gate = torch.ones_like(gate)
        diff = r[None, :, :, None] - z
        objective = (
            torch.maximum(levels * diff, (levels - 1) * diff) * gate[None, :, :, None]
        ).mean((2, 3))
        loss = torch.gather(objective, 1, boot).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.cat([head(x).reshape(len(x), 2, -1) for head in heads], -1)


def weighted_quantile(z, w, alpha):
    values, idx = z.flatten().sort()
    mass = w.expand_as(z).flatten()[idx]
    k = torch.searchsorted(mass.cumsum(0), mass.sum() * alpha)
    return values[k.clamp_max(len(values) - 1)]


def run(d, c, corrected, ablated):
    x, ref, _, r = d["train"]
    z = critic(x, r, c, ablated)
    adapter = Adapter(4, 2)
    nu = nn.Parameter(z.quantile(c["alpha"]))
    opt = torch.optim.Adam([*adapter.parameters(), nu], lr=c["lr"])
    for _ in range(c["steps"]):
        logp = adapter(x, ref).log_softmax(1)
        p = logp.exp()
        threshold = (
            weighted_quantile(z, p.detach().unsqueeze(-1), c["alpha"])
            if corrected
            else nu
        )
        shortfall = ((threshold - z).relu().mean(-1) * p).sum(1).mean()
        kl = (p * (logp - ref.log_softmax(1))).sum(1).mean()
        loss = -threshold + shortfall / c["alpha"] + c["kl"] * kl
        opt.zero_grad()
        loss.backward()
        opt.step()
    return evaluate(d, adapter, c)
