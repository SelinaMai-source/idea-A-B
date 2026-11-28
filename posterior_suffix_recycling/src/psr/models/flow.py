"""Shared lowdim conditional rectified-flow backbone (no stochastic layers)."""

import math
import torch
from torch import nn


def mlp(dimensions):
    layers = []
    for i, (n_in, n_out) in enumerate(zip(dimensions, dimensions[1:])):
        layers.append(nn.Linear(n_in, n_out))
        if i < len(dimensions) - 2:
            layers.append(nn.Mish())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim=23, H=4, action_dim=7, hidden=256, *, hidden_dims=None):
        super().__init__()
        self.H, self.action_dim, self.obs_dim = H, action_dim, obs_dim
        self.time = nn.Sequential(nn.Linear(16, 32), nn.Mish(), nn.Linear(32, 16))
        self.hidden_dims = tuple(
            hidden_dims if hidden_dims is not None else [hidden] * 3
        )
        self.net = mlp(
            [obs_dim + H * action_dim + 16, *self.hidden_dims, H * action_dim]
        )

    def forward(self, z, t, obs):
        t = torch.as_tensor(t, device=z.device, dtype=z.dtype).reshape(-1)
        if t.numel() == 1:
            t = t.expand(len(z))
        freq = torch.exp(
            torch.arange(8, device=z.device, dtype=z.dtype) * (-math.log(10000) / 7)
        )
        emb = t[:, None] * freq[None, :]
        emb = self.time(torch.cat([emb.sin(), emb.cos()], -1))
        return self.net(torch.cat([z.flatten(1), obs.flatten(1), emb], -1)).reshape_as(
            z
        )


class Critic(nn.Module):
    def __init__(self, obs_dim=23, *, hidden_dims=(256, 256, 256)):
        super().__init__()
        self.net = mlp([obs_dim, *hidden_dims, 1])

    def forward(self, obs):
        return self.net(obs.flatten(1)).squeeze(-1)
