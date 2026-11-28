"""Physical-coordinate densities and old-policy innovation pCN.
Shapes: trace [B,L+1,H,A], posterior states [B,M,L+1,H,A].
Final suffix is retained as an irrelevant placeholder but is never scored by q.
"""

import math
import time
from dataclasses import dataclass
import torch


def normal_logp(x, mu, sigma):
    x = x.double()
    mu = torch.as_tensor(mu, device=x.device, dtype=torch.float64)
    sigma = torch.as_tensor(sigma, device=x.device, dtype=torch.float64)
    return (
        -0.5 * ((x - mu) / sigma).square()
        - torch.log(sigma)
        - 0.5 * math.log(2 * math.pi)
    )


@dataclass(frozen=True)
class Chain:
    L: int = 4
    K: int = 2
    sigma: float = 0.05

    def __post_init__(self):
        if self.L < 1 or self.K < 1 or self.sigma <= 0:
            raise ValueError("L,K and sigma must be positive")

    def mean(self, actor, z, obs, l):
        return z + actor(z, l / self.L, obs) / self.L

    @torch.no_grad()
    def sample(self, actor, obs, generator):
        z = torch.randn(
            (len(obs), actor.H, actor.action_dim),
            device=obs.device,
            dtype=obs.dtype,
            generator=generator,
        )
        trace = [z]
        lp = normal_logp(z, 0, 1).sum((-1, -2))
        for l in range(self.L):
            mu = self.mean(actor, z, obs, l)
            z = mu + self.sigma * torch.randn(
                z.shape, device=z.device, dtype=z.dtype, generator=generator
            )
            lp = lp + normal_logp(z, mu, self.sigma).sum((-1, -2))
            trace.append(z)
        return torch.stack(trace, 1), lp

    def log_density(self, actor, obs, trace, mode="terminal_only_exact"):
        trace = trace.detach()
        obs = obs.detach()
        lp = normal_logp(trace[:, 0], 0, 1).sum((-1, -2))
        for l in range(self.L):
            mu = self.mean(actor, trace[:, l], obs, l)
            terms = normal_logp(trace[:, l + 1], mu, self.sigma)
            if mode == "all_step_prefix_mask" or (
                mode != "full_joint_exact" and l == self.L - 1
            ):
                terms = terms[:, : self.K]
            lp = lp + terms.sum((-1, -2))
        return lp

    @torch.no_grad()
    def innovations(self, old, obs, trace):
        xs = [trace[:, 0, self.K :]]
        for l in range(self.L - 1):
            mu = self.mean(old, trace[:, l], obs, l)
            xs.append((trace[:, l + 1, self.K :] - mu[:, self.K :]) / self.sigma)
        return torch.stack(xs, 1)

    @torch.no_grad()
    def reconstruct(self, old, obs, original, xi):
        z = original.detach().clone()
        z[:, 0, self.K :] = xi[:, 0]
        ll = torch.zeros(len(z), dtype=torch.float64, device=z.device)
        for l in range(self.L):
            mu = self.mean(old, z[:, l], obs, l)
            ll += normal_logp(z[:, l + 1, : self.K], mu[:, : self.K], self.sigma).sum(
                (-1, -2)
            )
            if l < self.L - 1:
                z[:, l + 1, self.K :] = mu[:, self.K :] + self.sigma * xi[:, l + 1]
        return z, ll

    @torch.no_grad()
    def posterior(self, old, obs, original, M, generator, rho=0.15, force_reject=False):
        if M < 1 or not 0 < rho <= 1:
            raise ValueError("invalid M or rho")
        t0 = time.perf_counter()
        if self.K == original.shape[2] or M == 1:
            return original.detach()[:, None].clone(), {
                "acceptance_rate": None,
                "suffix_movement": 0.0,
                "posterior_wall_seconds": time.perf_counter() - t0,
                "effective_M": 1,
            }
        old.eval()
        xi = self.innovations(old, obs, original)
        current = original.detach().clone()
        _, ll = self.reconstruct(old, obs, original, xi)
        states = [current.clone()]
        accepted = []
        for _ in range(M - 1):
            prop = math.sqrt(1 - rho * rho) * xi + rho * torch.randn(
                xi.shape, device=xi.device, generator=generator
            )
            candidate, pl = self.reconstruct(old, obs, original, prop)
            logu = torch.rand(
                len(xi), device=xi.device, generator=generator, dtype=torch.float64
            ).log()
            accept = logu < torch.minimum(torch.zeros_like(ll), pl - ll)
            if force_reject:
                accept = torch.zeros_like(accept)
            xi = torch.where(accept[:, None, None, None], prop, xi)
            current = torch.where(accept[:, None, None, None], candidate, current)
            ll = torch.where(accept, pl, ll)
            states.append(current.clone())
            accepted.append(accept.double())
        states = torch.stack(states, 1)
        movement = (
            (states[:, :, : self.L, self.K :] - original[:, None, : self.L, self.K :])
            .square()
            .mean()
            .sqrt()
        )
        return states, {
            "acceptance_rate": torch.stack(accepted).mean().item(),
            "suffix_movement": movement.item(),
            "posterior_wall_seconds": time.perf_counter() - t0,
            "effective_M": M,
        }


def log_ratio_average(chain, new, old, obs, states, mode="terminal_only_exact"):
    B, M = states.shape[:2]
    o = obs[:, None].expand(B, M, *obs.shape[1:]).reshape(B * M, *obs.shape[1:])
    z = states.detach().reshape(B * M, *states.shape[2:])
    with torch.no_grad():
        old_lp = chain.log_density(old, o, z, mode)
    ell = (chain.log_density(new, o, z, mode) - old_lp).reshape(B, M)
    return torch.logsumexp(ell, 1) - math.log(M), ell


def ppo_loss(log_ratio, advantage, epsilon=0.2):
    r = log_ratio.exp()
    if not torch.isfinite(r).all():
        raise FloatingPointError(
            "Nonfinite ratio: stop and diagnose, never silently clamp strict ratios"
        )
    a = advantage.detach().double()
    return -torch.minimum(r * a, r.clamp(1 - epsilon, 1 + epsilon) * a).mean()


def candidate_log_density(chain, policy, obs, states, mode):
    batch, candidates = states.shape[:2]
    expanded = obs.repeat_interleave(candidates, dim=0)
    return chain.log_density(policy, expanded, states.flatten(0, 1), mode).reshape(
        batch, candidates
    )


@dataclass(frozen=True)
class OldDensityCache:
    binding: tuple
    values: torch.Tensor

    @classmethod
    @torch.no_grad()
    def create(cls, chain, old, obs, states, mode, binding):
        return cls(binding, candidate_log_density(chain, old, obs, states, mode))

    def lookup(self, binding, indices):
        if binding != self.binding:
            raise ValueError(
                "Old density cache does not match rollout/policy/target/sampler"
            )
        return self.values[indices]


def weighted_log_ratio(ell, weights=None):
    if weights is None:
        return torch.logsumexp(ell, -1) - math.log(ell.shape[-1])
    return torch.logsumexp(ell + weights.detach().log(), -1)
