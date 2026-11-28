"""ReinFlow lowdim adaptation, retaining learned noise and upstream proxy conventions.
Port: PPOFlow.get_actions/get_logprobs/loss and ExploreNoiseNet.process_noise.
Clipping makes this a paper proxy; it is not strict Gaussian-path PPO.
"""

import math
import torch
from torch import nn
from torch.distributions import Normal


class ReinFlow(nn.Module):
    def __init__(self, policy, L=4, minimum=0.10, maximum=0.24):
        super().__init__()
        self.policy = policy
        self.L = L
        self.H = policy.H
        self.action_dim = policy.action_dim
        self.minimum, self.maximum = minimum, maximum
        self.noise = nn.Sequential(
            nn.Linear(policy.obs_dim + 16, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, self.H * self.action_dim),
        )

    def forward(self, z, t, obs):
        return self.policy(z, t, obs)

    def velocity_std(self, z, t, obs):
        ts = torch.as_tensor(t, device=z.device, dtype=z.dtype).reshape(-1)
        if ts.numel() == 1:
            ts = ts.expand(len(z))
        freq = torch.exp(
            torch.arange(8, device=z.device, dtype=z.dtype) * (-math.log(10000) / 7)
        )
        emb = ts[:, None] * freq
        emb = self.policy.time(torch.cat([emb.sin(), emb.cos()], -1)).detach()
        raw = self.noise(torch.cat([obs.flatten(1), emb], -1)).tanh()
        lv = (
            math.log(self.minimum**2)
            + (math.log(self.maximum**2) - math.log(self.minimum**2)) * (raw + 1) / 2
        )
        return self.policy(z, ts, obs), (0.5 * lv).exp().reshape_as(z)

    @torch.no_grad()
    def sample(self, obs, generator, deterministic=False):
        z = torch.randn(
            (len(obs), self.H, self.action_dim), device=obs.device, generator=generator
        )
        trace = [z.clone()]
        for l in range(self.L):
            v, std = self.velocity_std(z, l / self.L, obs)
            mu = (z + v / self.L).clamp(-1, 1)
            z = (
                mu
                if deterministic
                else mu
                + std
                * torch.randn(z.shape, device=z.device, generator=generator).clamp(
                    -3, 3
                )
            )
            if l == self.L - 1:
                z = z.clamp(-1, 1)
            trace.append(z.clone())
        return torch.stack(trace, 1)

    def logprob_entropy(self, obs, trace):
        lp = (
            Normal(torch.zeros_like(trace[:, 0]), 1).log_prob(trace[:, 0]).sum((-1, -2))
        )
        entropy = Normal(torch.zeros_like(trace[:, 0]), 1).entropy().sum((-1, -2))
        for l in range(self.L):
            v, std = self.velocity_std(trace[:, l], l / self.L, obs)
            mu = (trace[:, l] + v / self.L).clamp(-1, 1)
            d = Normal(mu, std)
            lp = lp + d.log_prob(trace[:, l + 1]).sum((-1, -2))
            entropy = entropy + d.entropy().sum((-1, -2))
        # Official runner: normalize both denoising horizon and H*A.
        return lp / ((self.L + 1) * self.H * self.action_dim), entropy / (
            (self.L + 1) * self.H * self.action_dim
        )


def loss(new_lp, old_lp, adv, epsilon=0.01):
    adv = (adv.detach() - adv.detach().mean()) / (adv.detach().std() + 1e-8)
    logratio = new_lp.clamp(-1, 1) - old_lp.detach().clamp(-1, 1)
    r = logratio.exp()
    return torch.maximum(
        -adv * r, -adv * r.clamp(1 - epsilon, 1 + epsilon)
    ).mean(), logratio
