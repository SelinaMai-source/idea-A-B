"""DDPM denoising-MDP adapter to the fixed official DPPO equations.
Official per-coordinate logprob clamping/mean and denoising discount retained.
"""

import copy
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


class DPPO(nn.Module):
    def __init__(self, actor, D=20, ft=10):
        super().__init__()
        self.policy = actor
        self.base = copy.deepcopy(actor).requires_grad_(False)
        self.D = D
        self.ft = ft
        self.H = actor.H
        self.action_dim = actor.action_dim
        x = np.linspace(0, D + 1, D + 1)
        ac = np.cos(((x / (D + 1) + 0.008) / 1.008) * np.pi * 0.5) ** 2
        ac = ac / ac[0]
        b = torch.tensor(np.clip(1 - ac[1:] / ac[:-1], 0, 0.999), dtype=torch.float32)
        a = 1 - b
        ac = a.cumprod(0)
        prev = torch.cat([torch.ones(1), ac[:-1]])
        self.register_buffer("ac", ac)
        self.register_buffer("c1", b * prev.sqrt() / (1 - ac))
        self.register_buffer("c2", (1 - prev) * a.sqrt() / (1 - ac))
        self.register_buffer("var", (b * (1 - prev) / (1 - ac)).clamp(min=1e-20))

    def forward(self, z, t, obs):
        return self.policy(z, t, obs)

    def mean_std(self, z, t, obs):
        t = torch.as_tensor(t, device=z.device, dtype=torch.long).reshape(-1)
        if t.numel() == 1:
            t = t.expand(len(z))
        with torch.no_grad():
            eps = self.base(z, t, obs)
        idx = t < self.ft
        if idx.any():
            eps = eps.index_copy(
                0, idx.nonzero().squeeze(-1), self.policy(z[idx], t[idx], obs[idx])
            )
        ac = self.ac[t, None, None]
        x0 = (z / ac.sqrt() - (1 / ac - 1).sqrt() * eps).clamp(-1, 1)
        return self.c1[t, None, None] * x0 + self.c2[t, None, None] * z, self.var[
            t, None, None
        ].sqrt().clamp(min=0.1)

    @torch.no_grad()
    def sample(self, obs, generator, deterministic=False):
        z = torch.randn(
            (len(obs), self.H, self.action_dim), device=obs.device, generator=generator
        )
        trace = []
        for t in reversed(range(self.D)):
            if t == self.ft - 1:
                trace.append(z.clone())
            mu, std = self.mean_std(z, t, obs)
            if deterministic:
                std = (
                    torch.zeros_like(std)
                    if t == 0
                    else self.var[t].sqrt().clamp(min=1e-3)
                )
            z = mu + std * torch.randn(
                z.shape, device=z.device, generator=generator
            ).clamp(-3, 3)
            if t < self.ft:
                trace.append(z.clone())
        return torch.stack(trace, 1)

    def logprobs(self, obs, trace):
        return torch.stack(
            [
                Normal(*self.mean_std(trace[:, i], self.ft - i - 1, obs)).log_prob(
                    trace[:, i + 1]
                )
                for i in range(self.ft)
            ],
            1,
        )

    def bc(self, obs, action, generator):
        t = torch.randint(self.D, (len(obs),), device=obs.device, generator=generator)
        eps = torch.randn(action.shape, device=action.device, generator=generator)
        z = (
            self.ac[t, None, None].sqrt() * action
            + (1 - self.ac[t, None, None]).sqrt() * eps
        )
        return (self.policy(z, t, obs) - eps).square().mean()


def loss(new_lp, old_lp, adv, inds, K=2, ft=10):
    new_lp = new_lp.clamp(-5, 2)[:, :K].mean((-1, -2))
    old_lp = old_lp.detach().clamp(-5, 2)[:, :K].mean((-1, -2))
    a = adv.detach()
    a = (a - a.mean()) / (a.std() + 1e-8)
    a = a.clamp(torch.quantile(a, 0.0), torch.quantile(a, 1.0))
    a = a * (0.99 ** (ft - inds - 1))
    logratio = new_lp - old_lp
    r = logratio.exp()
    t = inds.float() / (ft - 1)
    clip = 0.001 + (0.01 - 0.001) * (torch.exp(3 * t) - 1) / (math.exp(3) - 1)
    return torch.maximum(-a * r, -a * r.clamp(1 - clip, 1 + clip)).mean(), logratio
