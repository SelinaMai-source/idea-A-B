"""CFM and clipped proxy ported from fixed FPO PyTorch implementation.
See licenses/fpo* and BASELINE_AUDIT; this is not a Gaussian likelihood.
"""

import torch


def cfm(actor, obs, action, eps, t):
    xt = (1 - t) * eps + t * action
    return (
        (actor(xt, t.reshape(len(t)), obs) - (action - eps)).square().flatten(1).mean(1)
    )


def proxy(old_loss, new_loss):
    d = (old_loss.detach() - new_loss).clamp(-3, 3)
    return d.mean(1).clamp(-3, 3).exp()


@torch.no_grad()
def sample(actor, obs, generator, steps=10, *, zero_noise=False):
    shape = (len(obs), actor.H, actor.action_dim)
    z = (
        torch.zeros(shape, device=obs.device)
        if zero_noise
        else torch.randn(shape, device=obs.device, generator=generator)
    )
    for l in range(steps):
        z = z + actor(z, l / steps, obs) / steps
    return z


@torch.no_grad()
def cache(actor, obs, action, generator, N=50):
    eps = torch.randn(
        (len(obs), N, *action.shape[1:]), device=obs.device, generator=generator
    )
    t = torch.rand((len(obs), N, 1, 1), device=obs.device, generator=generator)
    old = loss_samples(actor, obs, action, eps, t)
    return eps, t, old


def loss_samples(actor, obs, action, eps, t, microbatch=256):
    B, N = eps.shape[:2]
    obs = obs[:, None].expand(B, N, *obs.shape[1:]).reshape(B * N, *obs.shape[1:])
    act = action[:, None].expand_as(eps).reshape(B * N, *action.shape[1:])
    e = eps.reshape_as(act)
    ts = t.reshape(B * N, 1, 1)
    return torch.cat(
        [
            cfm(
                actor,
                obs[s : s + microbatch],
                act[s : s + microbatch],
                e[s : s + microbatch],
                ts[s : s + microbatch],
            )
            for s in range(0, B * N, microbatch)
        ]
    ).reshape(B, N)
