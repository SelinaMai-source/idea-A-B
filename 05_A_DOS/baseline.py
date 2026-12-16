import torch
import numpy as np
from .env_data import evaluate
from embodied_shared.core import scores_to_tensor


def run(name, d, c):
    obs = d["ev"]["obs"]
    if name == "Fixed-Threshold":
        return evaluate(d, obs[:, :, 1], 0.65)
    if name == "Binary-Classifier":
        tr = d["train"]
        x = scores_to_tensor(tr["obs"])
        target = scores_to_tensor(np.arange(x.size(1)) >= tr["onset"][:, None])
        head = torch.nn.Linear(x.size(2), 1)
        opt = torch.optim.Adam(head.parameters(), lr=0.06)
        for _ in range(80):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                head(x).squeeze(-1), target
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return evaluate(
            d, head(scores_to_tensor(obs)).squeeze(-1).sigmoid().detach().numpy()
        )
    if name == "ReAct-Proactive":
        stalled = np.diff(obs[:, :, 0], prepend=0, axis=1) < 0.06
        confidence = obs[:, :, 3:].max(-1)
        return evaluate(
            d,
            0.5 * obs[:, :, 1]
            + 0.45 * obs[:, :, 2]
            + 0.25 * stalled * (1 - confidence),
        )
    raise KeyError(name)
