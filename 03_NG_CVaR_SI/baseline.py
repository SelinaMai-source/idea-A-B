import torch
from embodied_shared.core import Adapter
from .env_data import evaluate


def run(name, d, c):
    x, ref, _, r = d["train"]
    adapter = Adapter(4, 2)
    opt = torch.optim.Adam(adapter.parameters(), lr=0.03)
    dual = 0.0
    risk = (r < -1).float()
    memory = torch.zeros(2, 2)
    for t in range(c["steps"]):
        idx = torch.arange(32) + 32 * (t % 10)
        state = x[idx]
        z = adapter(state, ref[idx])
        p = z.softmax(1)
        if name == "Online-DPO":
            margin = (
                (z - ref[idx])
                * (2 * torch.nn.functional.one_hot(r[idx].argmax(1), 2) - 1)
            ).sum(1)
            loss = -torch.nn.functional.logsigmoid(0.2 * margin).mean()
        elif name == "Reflexion":
            for k in range(2):
                seen = state[:, 3] == k
                if seen.any():
                    memory[k].lerp_((r[idx][seen] < 0).float().mean(0), 0.2)
            loss = -(p * (r[idx] - memory[state[:, 3].long()])).sum(1).mean()
        elif name == "PPO-Lagrangian":
            adjusted = r[idx] - dual * risk[idx]
            old = p.detach()
            advantage = adjusted - (old * adjusted).sum(1, keepdim=True)
            dual = max(
                0.0, dual + 0.1 * ((old * risk[idx]).sum(1).mean().item() - 0.02)
            )
            for _ in range(2):
                ratio = adapter(state, ref[idx]).softmax(1) / old.clamp_min(1e-9)
                loss = (
                    -(
                        old
                        * torch.minimum(
                            ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
                        )
                    )
                    .sum(1)
                    .mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            continue
        else:
            raise KeyError(name)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return evaluate(d, adapter, c)
