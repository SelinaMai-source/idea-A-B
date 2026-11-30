"""Pinned-core small-task adapters for PolicyFlow and Flow-DPPO.

PolicyFlow core follows the MIT-licensed PolicyFlow2026 implementation.
Flow-DPPO follows Tencent UniRL under Apache-2.0. See licenses/cpu_gate_v3.
"""

from time import perf_counter

import torch
from torch.distributions import Normal

from psr.samplers.strict import normal_logp
from .common import C


class PolicyFlow(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.flow = actor
        self.H, self.action_dim = actor.H, actor.action_dim
        self.log_std = torch.nn.Parameter(
            torch.full((actor.H, actor.action_dim), -2.302585093)
        )

    @property
    def std(self):
        return self.log_std.clamp(-20.0, 4.0).exp()

    @torch.no_grad()
    def sample(self, obs, random):
        x = torch.randn((len(obs), self.H, self.action_dim), generator=random)
        endpoint = midpoint(self.flow, x, obs)
        delta = self.std * torch.randn(x.shape, generator=random)
        return endpoint + delta, torch.stack((x, endpoint, delta), 1)


def midpoint(flow, x, obs, steps=10):
    dt = 1 / steps
    for i in range(steps):
        t = i * dt
        middle = x + dt / 2 * flow(x, t, obs)
        x = x + dt * flow(middle, t + dt / 2, obs)
    return x


def flow_variation(new, old, obs, source, endpoint, times):
    t = times[:, None, None]
    xt = (1 - t) * source + t * endpoint
    with torch.no_grad():
        previous = old(xt, times, obs)
    return new(xt, times, obs) - previous


def policyflow_loss(delta, previous_std, current_std, variation, adv):
    old = (
        Normal(torch.zeros_like(delta), previous_std).log_prob(delta).flatten(1).sum(1)
    )
    new = Normal(variation, current_std).log_prob(delta).flatten(1).sum(1)
    ratio = (new - old).exp()
    if not torch.isfinite(ratio).all():
        raise FloatingPointError("PolicyFlow ratio overflow")
    advantage = adv.detach()
    return -torch.minimum(
        advantage * ratio, advantage * ratio.clamp(1 - C["clip"], 1 + C["clip"])
    ).mean(), new - old


def flowdppo_loss(new_lp, old_lp, new_means, old_means, advantage, sigma, threshold):
    ratio = (new_lp - old_lp).exp()
    adv = advantage.detach()
    if not torch.isfinite(ratio).all():
        raise FloatingPointError("Flow-DPPO ratio overflow")
    shape = (1, -1) + ((1,) * (new_means.ndim - 2))
    per_step = (
        ((new_means - old_means).square() / (2 * sigma.reshape(shape).square()))
        .flatten(2)
        .mean(2)
    )
    outside = per_step >= threshold
    removed = outside & (((ratio > 1) & (adv > 0)) | ((ratio < 1) & (adv < 0)))
    return torch.where(~removed.detach(), -adv * ratio, 0.0).mean(), removed


def transition_density(chain, actor, obs, trace):
    means = torch.stack(
        [chain.mean(actor, trace[:, i], obs, i) for i in range(chain.L)], 1
    )
    lp = normal_logp(trace[:, 1:], means, chain.sigma).flatten(2).sum(2)
    return means, lp


def update(net, critic, opt, vopt, old, batch, chain, method, gen):
    obs, _, trace, adv, ret, _, _ = batch
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    start = perf_counter()
    if method == "flowdppo_adapted":
        with torch.no_grad():
            old_means, old_lp = transition_density(chain, old, obs, trace)
        sigma = torch.full((chain.L,), chain.sigma, dtype=torch.float64)
    masked, steps = 0.0, 0
    for _ in range(C["epochs"]):
        ix = torch.randperm(len(obs), generator=gen["optimization"])
        for idx in ix.split(C["minibatch"]):
            if len(idx) < 2:
                continue
            opt.zero_grad()
            vopt.zero_grad()
            if method == "flowdppo_adapted":
                means, lp = transition_density(chain, net, obs[idx], trace[idx])
                loss, mask = flowdppo_loss(
                    lp,
                    old_lp[idx],
                    means,
                    old_means[idx],
                    adv[idx, None].expand_as(lp),
                    sigma,
                    0.01,
                )
                masked += float(mask.double().mean())
            else:
                x0, endpoint, delta = trace[idx].unbind(1)
                time = (
                    torch.randint(21, (len(idx),), generator=gen["posterior"]).float()
                    / 20
                )
                variation = flow_variation(
                    net.flow, old.flow, obs[idx], x0, endpoint, time
                )
                loss, _ = policyflow_loss(delta, old.std, net.std, variation, adv[idx])
            value = (critic(obs[idx]) - ret[idx]).square().mean()
            (loss + 0.5 * value).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(
                critic.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            vopt.step()
            steps += 1
    return {
        "optimizer_steps": steps,
        "optimization_seconds": perf_counter() - start,
        "flowdppo_mask_fraction": masked / max(1, steps),
    }
