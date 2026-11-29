"""Estimator comparisons on the exact scalar Gaussian nuisance model."""

import math
from time import perf_counter

import torch

from psr.algorithms import fpo
from psr.cpu_gate.common import write_csv

from .analytic import active, clipped_exact_mean, rmse, rng
from .components import pool_weights
from .runner import OUT


DTYPE = torch.float64
BETA = 0.8
CONTROL_SEED = 91521


def make_candidates(u, anchor, g):
    prior = torch.randn((len(u), 7), dtype=DTYPE, generator=g)
    center = BETA * u
    states = {
        "terminal_only_exact": (anchor[:, None], torch.ones_like(anchor[:, None]))
    }
    for M in (4, 8):
        pool = torch.cat((anchor[:, None], prior[:, : M - 1]), 1)
        ll = -0.5 * ((pool - center[:, None]).square() - pool.square())
        states[f"prior_pool_M{M}"] = pool, pool_weights(ll, 0)
    for name, rho in [("global_0.15", 0.15), ("global_1", 1.0)]:
        noise = prior[:, :3]
        current = anchor
        group = [current]
        for draw in noise.T:
            prop = math.sqrt(1 - rho * rho) * current + rho * draw
            delta = (prop - current) * center
            keep = torch.rand(len(u), dtype=DTYPE, generator=g).log() < delta.clamp(
                max=0
            )
            current = torch.where(keep, prop, current)
            group.append(current)
        paths = torch.stack(group, 1)
        states[name] = paths, torch.full_like(paths, 0.25)
    guide = torch.cat((anchor[:, None], center[:, None] + prior[:, :3]), 1)
    states["guide_full"] = guide, torch.full_like(guide, 0.25)
    states["shared_full"] = states["shared_diag"] = states["shared_rank4"] = states[
        "shared_rank8"
    ] = states["guide_full"]
    states["full_joint_exact"] = states["terminal_only_exact"]
    states["action_1"] = states["global_1"]
    return states


def summarize(method, scenario, level, a, b, u, ratio, grad_a, grad_b, seconds):
    marginal = (a * u - a * a / 2).exp()
    mask = active(ratio, u)
    reference_mask = active(marginal, u)
    grad_clipped_a, grad_clipped_b = grad_a * ~mask, grad_b * ~mask
    exact_grad = clipped_exact_mean(a)
    return dict(
        method=method,
        scenario=scenario,
        joint_kl=level,
        marginal_kl=a * a / 2,
        conditional_nuisance_kl=b * b / 2,
        outer_draws=len(u),
        seed=CONTROL_SEED,
        ratio_mean=float(ratio.mean()),
        ratio_rmse=rmse(ratio, marginal),
        active_clipping=float(mask.double().mean()),
        outside_clip=float(((ratio < 0.8) | (ratio > 1.2)).double().mean()),
        extra_clip=float((mask & ~reference_mask).double().mean()),
        missing_clip=float((~mask & reference_mask).double().mean()),
        disagreement=float((mask != reference_mask).double().mean()),
        surrogate=float(torch.minimum(u * ratio, u * ratio.clamp(0.8, 1.2)).mean()),
        behavior_gradient=float(grad_a.mean()),
        nuisance_gradient=float(grad_b.mean()),
        behavior_gradient_variance=float(grad_a.var()),
        nuisance_gradient_variance=float(grad_b.var()),
        gap_vs_true_behavior_gradient=float(grad_a.mean()) - 1,
        exact_clipped_behavior_gradient=exact_grad,
        clipped_behavior_gradient=float(grad_clipped_a.mean()),
        clipped_nuisance_gradient=float(grad_clipped_b.mean()),
        clipped_behavior_gradient_gap=float(grad_clipped_a.mean()) - exact_grad,
        true_reward_change=a,
        seconds=seconds,
    )


def proxy(u, v, a, b):
    """CFM proxy for a Gaussian target with exact conditional interpolation velocity."""
    n = min(len(u), 16384)
    g = rng(CONTROL_SEED + 5)
    old_action = torch.stack((u[:n], v[:n]), 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(
        torch.tensor([[1, BETA], [BETA, 1 + BETA**2]], dtype=DTYPE)
    )
    shift = torch.tensor([a, b], dtype=DTYPE, requires_grad=True)
    mean_jac = torch.tensor([[1, 0], [BETA, 1]], dtype=DTYPE).T @ eigenvectors
    ratios, gradients = [], []
    for obs in old_action.split(2048):
        action = obs @ eigenvectors
        noise = torch.randn((len(obs), 50, 2), dtype=DTYPE, generator=g)
        t = torch.rand((len(obs), 50, 1), dtype=DTYPE, generator=g)
        x = (1 - t) * noise + t * action[:, None]
        coefficient = (t * eigenvalues - (1 - t)) / (
            (1 - t).square() + t.square() * eigenvalues
        )
        prediction = coefficient * x
        residual = prediction - (action[:, None] - noise)
        sensitivity = (1 - t * coefficient).unsqueeze(-1) * mean_jac.T
        new_residual = residual + (sensitivity * shift).sum(-1)
        old_loss, new_loss = residual.square().mean(-1), new_residual.square().mean(-1)
        ratio = fpo.proxy(old_loss, new_loss)
        difference = old_loss - new_loss
        grad_loss = (new_residual.unsqueeze(-1) * sensitivity).sum(2)
        grad = (-grad_loss * (difference.abs() <= 3).unsqueeze(-1)).mean(1) * ratio[
            :, None
        ]
        ratios.append(ratio.detach())
        gradients.append((grad * obs[:, :1]).detach())
    grad = torch.cat(gradients)
    return torch.cat(ratios), grad[:, 0], grad[:, 1], u[:n]


def execute():
    g = rng(CONTROL_SEED)
    u, eps = torch.randn(2, 200000, dtype=DTYPE, generator=g)
    v = eps + BETA * u
    candidates = make_candidates(u, v, g)
    rows = []
    for scenario, shares in {
        "nuisance_only": (0.0, 1.0),
        "behavior_only": (1.0, 0.0),
        "both": (0.5, 0.5),
    }.items():
        for level in (0.02, 0.1, 0.5):
            a, b = (math.sqrt(2 * level * value) for value in shares)
            marginal = (a * u - a * a / 2).exp()
            for method, (samples, weights) in candidates.items():
                start = perf_counter()
                err = samples - BETA * u[:, None]
                cond = (b * err - b * b / 2).exp()
                ratio = marginal * (cond * weights).sum(1)
                gradient_b = u * marginal * (weights * cond * (err - b)).sum(1)
                gradient_a = u * ratio * (u - a)
                rows.append(
                    dict(
                        summarize(
                            method,
                            scenario,
                            level,
                            a,
                            b,
                            u,
                            ratio,
                            gradient_a,
                            gradient_b,
                            perf_counter() - start,
                        ),
                        kind="Gaussian ratio estimator",
                    )
                )
            start = perf_counter()
            ratio, grad_a, grad_b, probe_u = proxy(u, v, a, b)
            rows.append(
                dict(
                    summarize(
                        "fpo_adapted",
                        scenario,
                        level,
                        a,
                        b,
                        probe_u,
                        ratio,
                        grad_a,
                        grad_b,
                        perf_counter() - start,
                    ),
                    kind="CFM proxy on Gaussian distribution",
                )
            )
    write_csv(OUT / "nuisance_estimator_comparison.csv", rows)
    return rows
