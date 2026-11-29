"""Independent Gaussian and execution-mass checks for the v2 estimators."""

import math
from time import perf_counter

import torch
from scipy.integrate import quad
from scipy.special import ndtr

from psr.cpu_gate.common import TERMINAL, write_csv
from psr.cpu_gate.learn import actor
from psr.cpu_gate.posterior import physical
from psr.samplers.strict import Chain, weighted_log_ratio
from psr.utils import json_write

from .components import (
    Component,
    EffectDensity,
    effect_logp,
    full_guide,
    mean_vjp,
    pool_weights,
    propose,
    shared_shape,
    transform,
)
from .runner import OUT, BC_CHECKPOINTS


def rng(seed):
    return torch.Generator().manual_seed(seed)


def active(ratio, advantage):
    return ((advantage > 0) & (ratio > 1.2)) | ((advantage < 0) & (ratio < 0.8))


def rmse(a, b):
    return float((a - b).square().mean().sqrt())


def gaussian_pool():
    rows = []
    g = rng(140221)
    n = 20000
    dtype = torch.float64

    def normal(*shape):
        return torch.randn(shape, generator=g, dtype=dtype)

    for dim in (1, 14, 28, 56):
        for coupling in (0.0, 0.25, 0.75, 1.5):
            anchor = normal(n, dim)
            u = coupling * anchor + normal(n, dim)
            center = coupling * u / (1 + coupling**2)
            variance = 1 / (1 + coupling**2)
            advantage = u[:, 0] / math.sqrt(1 + coupling**2)
            delta = 0.3
            exact = (delta * center[:, 0] - 0.5 * delta**2 * (1 - variance)).exp()
            exact_grad = advantage * exact * (center[:, 0] - delta * (1 - variance))
            true_grad = coupling / math.sqrt(1 + coupling**2)
            for M in (1, 4, 8):
                started = perf_counter()
                states = torch.cat((anchor[:, None], normal(n, M - 1, dim)), 1)
                ll = -0.5 * (u[:, None] - coupling * states).square().sum(-1)
                w = pool_weights(ll, 0)
                f = states[:, :, 0]
                ell = delta * f - 0.5 * delta**2
                ratio = weighted_log_ratio(ell, w).exp()
                grad = advantage * (w * ell.exp() * (f - delta)).sum(1)
                init_grad = advantage * (w * f).sum(1)
                grad_clipped = grad * ~active(ratio, advantage)
                exact_clipped = exact_grad * ~active(exact, advantage)
                error = (w * f).sum(1) - center[:, 0]
                se = error.std().item() / math.sqrt(n)
                assert abs(error.mean()) <= 6 * se + 1e-12
                assert abs(
                    init_grad.mean() - true_grad
                ) <= 6 * init_grad.std() / math.sqrt(n)
                assert (w >= 0).all() and not w.requires_grad
                torch.testing.assert_close(w.sum(1), torch.ones(n, dtype=dtype))
                torch.testing.assert_close(
                    weighted_log_ratio(ell.flip(1), w.flip(1)),
                    weighted_log_ratio(ell, w),
                )
                torch.testing.assert_close(
                    weighted_log_ratio(ell * 0, w), torch.zeros(n, dtype=dtype)
                )
                if M == 1:
                    torch.testing.assert_close(ratio, ell[:, 0].exp())
                theta = torch.tensor(delta, dtype=dtype, requires_grad=True)
                test = weighted_log_ratio(theta * f - 0.5 * theta**2, w).exp()
                (d,) = torch.autograd.grad((advantage * test).mean(), theta)
                torch.testing.assert_close(d, grad.mean())
                rows.append(
                    dict(
                        dimension=dim,
                        coupling=coupling,
                        M=M,
                        n=n,
                        seed=140221,
                        anchor_weight=float(w[:, 0].mean()),
                        max_weight=float(w.max(1).values.mean()),
                        concentration=float(w.square().sum(1).mean()),
                        movement=float(
                            (w * (f - f[:, :1]).square()).sum(1).mean().sqrt()
                        ),
                        ratio_rmse=rmse(ratio, exact),
                        gradient_variance=float(init_grad.var()),
                        gradient_bias=float(init_grad.mean()) - true_grad,
                        conditional_mean_error=float(error.mean()),
                        conditional_mean_error_se=se,
                        clipped_gradient_rmse=rmse(grad_clipped, exact_clipped),
                        seconds=perf_counter() - started,
                    )
                )
    return rows


class LinearActor(torch.nn.Module):
    def __init__(self, H, A, heterogeneous=False):
        super().__init__()
        self.H, self.action_dim, self.heterogeneous = H, A, heterogeneous

    def forward(self, z, t, obs):
        flipped = z.flip(1)
        coupling = (0.12 + 0.10 * obs[:, :1, None]) if self.heterogeneous else 0.12
        return 4 * (-0.25 * z + coupling * flipped)


def linear_shared():
    rows = []
    seed = 81731
    for H, K, A, hetero in [
        (4, 2, 2, False),
        (4, 2, 2, True),
        (4, 2, 7, False),
        (4, 2, 7, True),
        (8, 4, 7, False),
    ]:
        old, chain = LinearActor(H, A, hetero), Chain(K=K)
        g = rng(seed)
        obs = torch.rand(1536, 4, generator=g, dtype=torch.float64) * 2 - 1
        raw, _ = chain.sample(old, obs, g)
        cal = torch.rand(16, 4, generator=rng(seed + 1), dtype=torch.float64) * 2 - 1
        cal_trace, _ = chain.sample(old, cal, rng(seed + 2))
        shape = raw[:, : chain.L, K:].shape[1:]
        cfg = Component("shared_full")
        cov, chol, _ = shared_shape(chain, old, cal, cal_trace, shape, cfg)
        mean = mean_vjp(chain, old, obs, raw, shape, cov)
        full_mean, full_chol = full_guide(chain, old, obs, raw)
        ref_shape_error = float((chol - full_chol).abs().max())
        ref_mean_error = float((mean - full_mean).abs().max())
        vjp_error = 0.0
        for i in range(3):
            x = raw.new_zeros(shape.numel())

            def residual(xi):
                return physical(
                    chain,
                    old,
                    obs[i : i + 1],
                    raw[i : i + 1],
                    xi.reshape(1, *shape),
                    "partial",
                )[1][0]

            reference = -(cov @ torch.func.jacrev(residual)(x).T @ residual(x))
            vjp_error = max(vjp_error, float((reference - mean[i]).abs().max()))
        assert vjp_error < 1e-9
        if not hetero:
            assert max(ref_shape_error, ref_mean_error) < 1e-9
        for _ in range(3):
            xi = mean + torch.randn(mean.shape, generator=g, dtype=mean.dtype) @ chol.T
            anchor = chain.innovations(old, obs, raw).flatten(1)
            anchor_r = torch.linalg.solve_triangular(
                full_chol, (anchor - full_mean).unsqueeze(-1), upper=False
            ).squeeze(-1)
            candidate_r = torch.linalg.solve_triangular(
                full_chol, (xi - full_mean).unsqueeze(-1), upper=False
            ).squeeze(-1)
            p = torch.linalg.solve_triangular(chol, (xi - mean).T, upper=False).T
            x = torch.linalg.solve_triangular(chol, (anchor - mean).T, upper=False).T
            alpha = (
                (
                    -0.5
                    * (
                        candidate_r.square()
                        - anchor_r.square()
                        - p.square()
                        + x.square()
                    ).sum(1)
                )
                .clamp(max=0)
                .exp()
            )
            choice = torch.rand(len(obs), generator=g) < alpha
            updated = torch.where(choice[:, None], candidate_r, anchor_r)
            assert abs(updated.mean()) < 0.04 and abs(updated.var() - 1) < 0.06
            if not hetero:
                assert float(alpha.mean()) > 1 - 1e-9
            rows.append(
                dict(
                    H=H,
                    K=K,
                    dimension=shape.numel(),
                    case="heterogeneous" if hetero else "common",
                    calibration_B=len(cal),
                    observations=len(obs),
                    vjp_error=vjp_error,
                    full_chol_max_gap=ref_shape_error,
                    full_mean_max_gap=ref_mean_error,
                    acceptance=float(alpha.mean()),
                    posterior_whitened_mean=float(updated.mean()),
                    posterior_whitened_variance=float(updated.var()),
                    seed=seed,
                )
            )
    return rows


def effect_check():
    g = rng(17152)
    rows = []
    for task in ("T1", "T2"):
        for center in (-12.0, -1.04, -0.51, 0.0, 0.49, 0.96, 12.0):
            mu = torch.tensor(center, dtype=torch.float64, requires_grad=True)
            ys = torch.tensor([-1.0, 0.0, 1.0])
            sigma = 0.05
            prob = effect_logp(task, ys, mu, sigma)
            (grad,) = torch.autograd.grad(prob.sum(), mu)
            h = 1e-5
            fd = (
                effect_logp(task, ys, mu + h, sigma).sum()
                - effect_logp(task, ys, mu - h, sigma).sum()
            ) / (2 * h)
            assert torch.isfinite(prob).all() and torch.isfinite(grad)
            torch.testing.assert_close(grad, fd, atol=1e-4, rtol=1e-5)
            if task == "T2":
                assert abs(prob.exp().sum() - 1) < 1e-12
            else:
                torch.testing.assert_close(
                    prob.exp()[[0, 2]],
                    torch.tensor(
                        [ndtr((-1 - center) / sigma), ndtr((center - 1) / sigma)],
                        dtype=torch.float64,
                    ),
                )
            sampled = transform(task, center + sigma * torch.randn(50000, generator=g))
            observed = torch.stack([(sampled == y).double().mean() for y in ys])
            expected = prob.exp().detach()
            mask = slice(None) if task == "T2" else [0, 2]
            assert (observed[mask] - expected[mask]).abs().max() < 0.012
            rows.append(
                dict(
                    task=task,
                    mu=center,
                    sigma=sigma,
                    finite_difference_error=float((grad - fd).abs()),
                    negative_mass=float(expected[0]),
                    positive_mass=float(expected[2]),
                    zero_mass=float(expected[1]) if task == "T2" else None,
                    max_mc_frequency_error=float(
                        (observed[mask] - expected[mask]).abs().max()
                    ),
                )
            )
    chain = Chain()
    for case in ("random", "bc"):
        net = actor("T1").requires_grad_(False)
        if case == "bc":
            net.load_state_dict(
                torch.load(BC_CHECKPOINTS / "bc_flow.pt", weights_only=False)["actor"]
            )
        obs = torch.randn(32, 4, generator=g)
        trace, _ = chain.sample(net, obs, g)
        for task in ("T1", "T2"):
            score = EffectDensity(chain, task)
            actual_task = "T1"
            changed = trace.clone()
            changed[:, -1, chain.K :] += 100
            lp = score.log_density(net, obs, trace, TERMINAL)
            torch.testing.assert_close(
                lp, score.log_density(net, obs, changed, TERMINAL)
            )
            if task == "T1":
                interior = (trace[:, -1, : chain.K].abs() < 1).flatten(1).all(1)
                torch.testing.assert_close(
                    lp[interior], chain.log_density(net, obs, trace)[interior]
                )
            for spec in (
                Component("pool", M=1),
                Component("effect_pool"),
                Component("shared_full"),
            ):
                states, weights, _ = propose(
                    chain, net, obs, trace, spec, actual_task, g, rng(2300)
                )
                assert not states.requires_grad and not weights.requires_grad
                assert all(p.grad is None for p in net.parameters())
                if spec.M == 1:
                    assert torch.equal(states[:, 0], trace)
                torch.testing.assert_close(
                    transform(task, trace[:, None, -1, : chain.K]).expand(
                        -1, states.shape[1], -1, -1
                    ),
                    transform(task, states[:, :, -1, : chain.K]),
                )
                torch.testing.assert_close(
                    weighted_log_ratio(weights * 0, weights), weights[:, 0] * 0
                )
    return rows


def clipped_exact_mean(shift):
    def integrand(u):
        r = math.exp(shift * u - shift**2 / 2)
        is_clipped = (u > 0 and r > 1.2) or (u < 0 and r < 0.8)
        return (
            0
            if is_clipped
            else u * r * (u - shift) * math.exp(-u * u / 2) / math.sqrt(2 * math.pi)
        )

    points = [0.0]
    if shift:
        points.extend(
            [(math.log(bound) + shift**2 / 2) / shift for bound in (0.8, 1.2)]
        )
    bounds = [-12, *sorted(points), 12]
    return sum(
        quad(integrand, a, b, epsabs=1e-12)[0] for a, b in zip(bounds, bounds[1:])
    )


def nuisance():
    seed, n, beta = 91521, 200000, 0.8
    g = rng(seed)
    u, eps = torch.randn(2, n, generator=g, dtype=torch.float64)
    v = eps + beta * u
    rows = []
    for scenario, shares in {
        "nuisance_only": (0.0, 1.0),
        "behavior_only": (1.0, 0.0),
        "both": (0.5, 0.5),
    }.items():
        for level in (0.02, 0.1, 0.5):
            a, b = (math.sqrt(2 * level * value) for value in shares)
            conditional = v - beta * u
            marginal = (a * u - a * a / 2).exp()
            exact_active = active(marginal, u)
            reference_grad = clipped_exact_mean(a)
            for method, ratio, conditional_score in [
                (
                    "full_joint_exact",
                    marginal * (b * conditional - b * b / 2).exp(),
                    conditional - b,
                ),
                (
                    "terminal_only_exact",
                    marginal * (b * conditional - b * b / 2).exp(),
                    conditional - b,
                ),
                ("exact_partial_marginal", marginal, torch.zeros_like(u)),
                ("exact_final_marginal", marginal, torch.zeros_like(u)),
            ]:
                clipped = active(ratio, u)
                grad_a, grad_b = u * ratio * (u - a), u * ratio * conditional_score
                clipped_a, clipped_b = grad_a * ~clipped, grad_b * ~clipped
                rows.append(
                    dict(
                        case="analytic",
                        scenario=scenario,
                        method=method,
                        beta=beta,
                        seed=seed,
                        outer_draws=n,
                        joint_kl=level,
                        marginal_kl=a * a / 2,
                        conditional_nuisance_kl=b * b / 2,
                        true_behavior_gradient=1.0,
                        true_nuisance_gradient=0.0,
                        ratio_mean=float(ratio.mean()),
                        ratio_rmse=rmse(ratio, marginal),
                        marginal_ratio_mean=float(marginal.mean()),
                        ratio_outside=float(
                            ((ratio < 0.8) | (ratio > 1.2)).double().mean()
                        ),
                        active_clipping=float(clipped.double().mean()),
                        extra_clip=float((clipped & ~exact_active).double().mean()),
                        missing_clip=float((~clipped & exact_active).double().mean()),
                        disagreement=float((clipped != exact_active).double().mean()),
                        behavior_gradient=float(grad_a.mean()),
                        behavior_gradient_bias=float(grad_a.mean()) - 1,
                        nuisance_gradient=float(grad_b.mean()),
                        behavior_gradient_variance=float(grad_a.var()),
                        nuisance_gradient_variance=float(grad_b.var()),
                        surrogate=float(
                            torch.minimum(u * ratio, u * ratio.clamp(0.8, 1.2)).mean()
                        ),
                        exact_clipped_behavior_gradient=reference_grad,
                        clipped_behavior_gradient=float(clipped_a.mean()),
                        clipped_nuisance_gradient=float(clipped_b.mean()),
                        clipped_behavior_gradient_gap=float(clipped_a.mean())
                        - reference_grad,
                        true_reward_change=a,
                    )
                )
    return rows


def execute():
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    pool, shared, effect, clipping = (
        gaussian_pool(),
        linear_shared(),
        effect_check(),
        nuisance(),
    )
    write_csv(OUT / "candidate_pool_diagnostics.csv", pool)
    write_csv(OUT / "shared_gaussian_correctness.csv", shared)
    write_csv(OUT / "effect_density_diagnostics.csv", effect)
    write_csv(OUT / "nuisance_clipping.csv", clipping)
    json_write(
        OUT / "new_component_correctness.json",
        dict(
            status="PASS",
            gaussian_pool_cases=len(pool),
            shared_cases=len(shared),
            effect_cases=len(effect),
            nuisance_cases=len(clipping),
            seconds=perf_counter() - start,
        ),
    )
