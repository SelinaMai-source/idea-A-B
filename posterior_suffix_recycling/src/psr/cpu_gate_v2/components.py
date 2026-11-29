"""Frozen old-policy proposals and execution-effect densities."""

from dataclasses import dataclass
from time import perf_counter

import torch

from psr.cpu_gate.posterior import (
    Kernel,
    candidates,
    gaussian_guide,
    guide_logpdf,
    physical,
)
from psr.cpu_gate.tasks import contexts
from psr.samplers.strict import normal_logp


@dataclass(frozen=True)
class Component:
    kind: str
    M: int = 4
    bank: int = 16
    rank: int = 0


METHODS = {
    "global_0.15": Kernel("global_0.15"),
    "global_1": Kernel("global_1", 1),
    "action_1": Kernel("action_1", 1, block="action"),
    "guide_full": Kernel("guide_full", guide="full"),
    "shared_full": Component("shared_full"),
    "shared_diag": Component("shared_diag"),
    "shared_rank4": Component("shared_rank", rank=4),
    "shared_rank8": Component("shared_rank", rank=8),
    "prior_pool_M4": Component("pool"),
    "prior_pool_M8": Component("pool", M=8),
    "terminal_effect_M1": Component("effect", M=1),
    "effect_pool_M4": Component("effect_pool"),
    "effect_pool_M8": Component("effect_pool", M=8),
}


def effect_logp(task, y, mu, sigma):
    """Log mass for T2 bins, or log density/mass for T1's mixed measure."""
    y, mu = y.double(), mu.double()
    if task == "T1":
        return torch.where(
            y <= -1,
            torch.special.log_ndtr((-1 - mu) / sigma),
            torch.where(
                y >= 1,
                torch.special.log_ndtr((mu - 1) / sigma),
                normal_logp(y, mu, sigma),
            ),
        )
    lo, hi = (-0.5 - mu) / sigma, (0.5 - mu) / sigma
    # Select a well-conditioned tail before logdiffexp, including for backward.
    positive = lo > 0
    left = torch.special.log_ndtr(torch.where(positive, -lo, hi))
    right = torch.special.log_ndtr(torch.where(positive, -hi, lo))
    middle = left + torch.log(-torch.expm1(right - left))
    return torch.where(
        y < 0,
        torch.special.log_ndtr(lo),
        torch.where(y > 0, torch.special.log_ndtr(-hi), middle),
    )


def transform(task, raw):
    clipped = raw.clamp(-1, 1)
    return clipped.round() if task == "T2" else clipped


@dataclass(frozen=True)
class EffectDensity:
    chain: object
    task: str

    def log_density(self, policy, obs, trace, mode):
        chain = self.chain
        trace, obs = trace.detach(), obs.detach()
        lp = normal_logp(trace[:, 0], 0, 1).sum((-1, -2))
        for layer in range(chain.L - 1):
            mean = chain.mean(policy, trace[:, layer], obs, layer)
            lp = lp + normal_logp(trace[:, layer + 1], mean, chain.sigma).sum((-1, -2))
        mu = chain.mean(policy, trace[:, -2], obs, chain.L - 1)[:, : chain.K]
        y = transform(self.task, trace[:, -1, : chain.K])
        return lp + effect_logp(self.task, y, mu, chain.sigma).sum((-1, -2))


def shared_shape(chain, old, obs, raw, shape, config):
    start = perf_counter()

    def residual(xi, o, r):
        return physical(chain, old, o[None], r[None], xi.reshape(1, *shape), "partial")[
            1
        ][0]

    zero = raw.new_zeros((len(obs), shape.numel()))
    jac = torch.func.vmap(torch.func.jacrev(residual))(zero, obs, raw).double()
    jac_seconds = perf_counter() - start
    start = perf_counter()
    information = (jac.transpose(-1, -2) @ jac).mean(0)
    identity = torch.eye(information.shape[0], dtype=information.dtype)
    if config.rank:
        values, vectors = torch.linalg.eigh(information)
        vectors, values = (
            vectors[:, -config.rank :],
            values[-config.rank :].clamp_min(0),
        )
        cov = identity - (vectors * (values / (1 + values))) @ vectors.T
    else:
        cov = torch.cholesky_inverse(torch.linalg.cholesky(identity + information))
        if config.kind.endswith("_diag"):
            cov = cov.diag().diag()
    chol = torch.linalg.cholesky(cov)
    return (
        cov.detach(),
        chol.detach(),
        {
            "jacobian_seconds": jac_seconds,
            "factorization_seconds": perf_counter() - start,
            "calibration_reverse_directions": len(obs) * jac.shape[1],
        },
    )


def mean_vjp(chain, old, obs, raw, shape, cov):
    with torch.enable_grad():
        zero = raw.new_zeros((len(obs), *shape), requires_grad=True)
        _, res = physical(chain, old, obs, raw, zero, "partial")
        (gradient,) = torch.autograd.grad(0.5 * res.double().square().sum(), zero)
    return -(gradient.detach().flatten(1).double() @ cov)


def independent_calibration(chain, old, config, task, rng):
    if task == "T1":
        obs = contexts(config.bank, rng)
    else:
        # Predefined synthetic board coordinates, independent of rollout occupancy.
        obs = (torch.randint(25, (config.bank, 2), generator=rng).float() - 12) / 12
    raw, _ = chain.sample(old, obs, rng)
    return obs, raw


def pool_weights(log_target, log_proposal):
    return (log_target - log_proposal).softmax(dim=1).detach()


def shared_pool(config, M):
    return Component(
        config.kind.replace("shared", "guided_pool"), M, config.bank, config.rank
    )


@torch.no_grad()
def propose(chain, old, obs, raw, config, task, rng, calibration):
    if isinstance(config, Kernel):
        return candidates(chain, old, obs, raw, config, rng)
    if config is None or config.M == 1 or chain.K == raw.shape[2]:
        return raw[:, None], torch.ones(len(raw), 1, dtype=torch.float64), {}
    start = perf_counter()
    anchor = chain.innovations(old, obs, raw)
    shape = anchor.shape[1:]
    is_pool = "pool" in config.kind
    has_guide = config.kind.startswith(("shared", "guided"))
    is_effect = config.kind == "effect_pool"
    stats = {}
    guide_seconds = 0.0
    if has_guide:
        guide_start = perf_counter()
        cal_obs, cal_raw = independent_calibration(
            chain, old, config, task, calibration
        )
        stats["calibration_seconds"] = perf_counter() - guide_start
        cov, chol, breakdown = shared_shape(chain, old, cal_obs, cal_raw, shape, config)
        stats.update(breakdown)
        t = perf_counter()
        mean = mean_vjp(chain, old, obs, raw, shape, cov)
        stats["mean_vjp_seconds"] = perf_counter() - t
        stats["mean_reverse_passes"] = 1
        guide_seconds = perf_counter() - guide_start

    def score(xi):
        path, residual = physical(chain, old, obs, raw, xi, "partial")
        if is_effect:
            mu = chain.mean(old, path[:, -2], obs, chain.L - 1)[:, : chain.K]
            y = transform(task, raw[:, -1, : chain.K])
            earlier = residual[:, : -mu[0].numel()]
            ll = -0.5 * earlier.double().square().sum(-1)
            ll += effect_logp(task, y, mu, chain.sigma).sum((-1, -2))
        else:
            ll = -0.5 * residual.double().square().sum(-1)
        if has_guide:
            flat = xi.flatten(1).double()
            ll = ll - 0.5 * flat.square().sum(-1) - guide_logpdf(flat, mean, chol)
        return path, ll

    path = raw
    _, log_w = score(anchor)
    paths, logs, accepts = [raw], [log_w], []
    draw_seconds = score_seconds = proposal_seconds = 0.0
    for _ in range(config.M - 1):
        t = perf_counter()
        if has_guide:
            eps = torch.randn(mean.shape, generator=rng, dtype=torch.float64)
            xi = (mean + eps @ chol.T).reshape_as(anchor).to(anchor.dtype)
        else:
            xi = torch.randn(anchor.shape, generator=rng, dtype=anchor.dtype)
        draw_seconds += perf_counter() - t
        t = perf_counter()
        proposal, candidate_w = score(xi)
        score_seconds += perf_counter() - t
        t = perf_counter()
        if is_pool:
            paths.append(proposal)
            logs.append(candidate_w)
        else:
            accepted = torch.rand(
                len(obs), generator=rng, dtype=torch.float64
            ).log() < (candidate_w - log_w).clamp(max=0)
            path = torch.where(accepted[:, None, None, None], proposal, path)
            log_w = torch.where(accepted, candidate_w, log_w)
            accepts.append(accepted.double())
            paths.append(path)
        proposal_seconds += perf_counter() - t
    states = torch.stack(paths, 1)
    if is_pool:
        weights = pool_weights(torch.stack(logs, 1), 0)
    else:
        weights = torch.full((len(obs), config.M), 1 / config.M, dtype=torch.float64)
    move = (states - raw[:, None]).double().flatten(2).square().mean(2)
    return (
        states,
        weights,
        dict(
            stats,
            posterior_seconds=perf_counter() - start,
            guide_seconds=guide_seconds,
            draw_seconds=draw_seconds,
            proposal_score_seconds=score_seconds,
            proposal_seconds=proposal_seconds,
            reconstruction_forward_batches=chain.L * config.M
            + (chain.L * config.M if is_effect else 0),
            proposal_count=len(obs) * (config.M - 1),
            acceptance=float(torch.stack(accepts).mean()) if accepts else None,
            movement=float((move * weights).sum(1).mean().sqrt()),
            max_weight=float(weights.max(1).values.mean()),
            anchor_weight=float(weights[:, 0].mean()),
            weight_concentration=float(weights.square().sum(1).mean()),
            weight_sum_error=float((weights.sum(1) - 1).abs().max()),
        ),
    )


def full_guide(chain, old, obs, raw):
    return gaussian_guide(
        chain, old, obs, raw, raw[:, : chain.L, chain.K :].shape[1:], "partial", "full"
    )
