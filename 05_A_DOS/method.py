import torch
from torch import nn
from embodied_shared.core import scores_to_tensor
from .env_data import evaluate


def snell(g, transition, gamma, cost):
    v = g.clone()
    for t in reversed(range(g.size(0) - 1)):
        v[t] = torch.maximum(g[t], gamma * transition[t] @ v[t + 1] - cost)
    return v


def run(d, c, corrected, ablated):
    tr = d["train"]
    x = scores_to_tensor(tr["obs"])
    belief = nn.GRU(x.size(2), 12, batch_first=True)
    projection = nn.Linear(12, 3)

    def encode(x):
        return projection(belief(x)[0]).sigmoid()

    opt = torch.optim.Adam([*belief.parameters(), *projection.parameters()], lr=0.04)
    for _ in range(65):
        loss = (encode(x) - x[:, :, :3]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        b = encode(x)
        z = encode(scores_to_tensor(d["ev"]["obs"]))
    g = scores_to_tensor(tr["reward"])
    scores = torch.ones(z.shape[:2])
    value = g[:, -1]
    for t in reversed(range(g.size(1) - 1)):
        cont = c["gamma"] * value - c["cost"] if corrected else value
        if ablated:
            cont = torch.zeros_like(value)
        stop = nn.Sequential(nn.Linear(3, 12), nn.Tanh(), nn.Linear(12, 1))
        opt = torch.optim.Adam(stop.parameters(), lr=c["lr"])
        for _ in range(c["epochs"]):
            f = stop(b[:, t]).squeeze(-1).sigmoid()
            loss = -(f * g[:, t] + (1 - f) * cont).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            value = torch.where(stop(b[:, t]).squeeze(-1) >= 0, g[:, t], cont)
            scores[:, t] = stop(z[:, t]).squeeze(-1).sigmoid()
    return evaluate(d, scores.numpy())
