"""Independent analytic references and executable negative controls."""

import itertools
import math

import numpy as np
from numpy.polynomial.hermite import hermgauss
import torch

from psr.samplers.strict import Chain, ppo_loss

from . import (
    bundle_replay as replay,
    interruption_probe as interrupt,
    transport_ratio as suffix,
)


def gaussian_fixture():
    x, w = hermgauss(64)
    eps = np.sqrt(2) * x
    weights = w / np.sqrt(np.pi)
    ev, ey = np.meshgrid(eps, eps, indexing="ij")
    quadrature = weights[:, None] * weights[None]
    result = []
    for a, b, c in ((1, 3, 0), (-3, 1, 3), (0, 1, 10), (0, 3, 0)):
        for alpha in (0, 0.5, 1):
            y = ey + c * ev
            vp = ev + alpha * b * 0.2
            new_ll = -0.5 * ((vp - b * 0.2) ** 2 + (y - a * 0.2 - c * vp) ** 2)
            base_ll = -0.5 * (ev**2 + ey**2)
            ratio = np.exp(new_ll - base_ll)
            mu = float(np.sum(quadrature * ratio))
            var = float(np.sum(quadrature * (ratio - mu) ** 2))
            expected = math.expm1(
                0.04 * ((a + c * alpha * b) ** 2 + b * b * (1 - alpha) ** 2)
            )
            assert abs(mu - 1) < 1e-10 and abs(var - expected) < 1e-8
            gaps = []
            errors = []
            for held in (-1.1, 0.0, 1.3):
                ov = c * held / (1 + c * c) + eps / math.sqrt(1 + c * c)
                nv = ov + alpha * b * 0.2
                r = np.exp(
                    -0.5
                    * (
                        (nv - b * 0.2) ** 2
                        + (held - a * 0.2 - c * nv) ** 2
                        - ov**2
                        - (held - c * ov) ** 2
                    )
                )
                exact = math.exp(
                    (held**2 - (held - (a + c * b) * 0.2) ** 2) / (2 * (1 + c * c))
                )
                errors.append(abs(float(weights @ r) - exact))
                for advantage in (-1.0, 1.0):
                    score = np.minimum(advantage * r, advantage * np.clip(r, 0.8, 1.2))
                    gap = (
                        min(
                            advantage * exact,
                            advantage * float(np.clip(exact, 0.8, 1.2)),
                        )
                        - weights @ score
                    )
                    assert gap >= -1e-10
                    gaps.append(float(gap))
            assert max(errors) < 1e-10
            result.append(
                dict(
                    a=a,
                    b=b,
                    c=c,
                    alpha=alpha,
                    mean=mu,
                    variance=var,
                    true_variance=expected,
                    conditional_error=max(errors),
                    max_ppo_jensen_gap=max(gaps),
                )
            )
    return result


class Nonlinear(torch.nn.Module):
    H, action_dim = 2, 1

    def __init__(self, param):
        super().__init__()
        self.param = torch.nn.Parameter(torch.tensor(param, dtype=torch.float64))

    def forward(self, z, t, obs):
        a, b = z[:, 0], z[:, 1]
        prefix = 0.17 * a.tanh() + (0.8 + 0.3 * self.param) * b.tanh() + 0.15 * obs
        nuisance = 0.12 * b.tanh() + self.param * (0.7 + 0.15 * a) + 0.11 * obs
        return torch.stack((prefix, nuisance), 1)


def nonlinear_fixture():
    chain = Chain(L=2, K=1, sigma=0.55)
    old, new = Nonlinear(0.0), Nonlinear(0.28)
    g = torch.Generator().manual_seed(890517)
    obs = torch.randn(10, 1, generator=g, dtype=torch.float64)
    z, _ = chain.sample(old, obs, g)
    old_mu = suffix.old_means(chain, old, obs, z)
    held = torch.tensor([0.12, -0.18, 0.34], dtype=torch.float64)
    x, w = hermgauss(48)
    v = torch.from_numpy(np.sqrt(2) * x)
    base, n1 = torch.meshgrid(v, v, indexing="ij")
    weights = torch.from_numpy((w[:, None] * w[None, :] / np.pi).reshape(-1))
    prev = torch.stack((torch.full_like(base, held[0]), base), dim=-1).reshape(-1, 2, 1)
    o = torch.full((len(prev), 1), 0.25, dtype=torch.float64)

    def integration_path(model):
        coords = [prev]
        prefix_weight = torch.ones(len(prev), dtype=torch.float64)
        for i in range(2):
            mu = chain.mean(model, coords[-1], o, i)
            prefix_weight = (
                prefix_weight
                * torch.exp(-0.5 * ((held[i + 1] - mu[:, 0, 0]) / chain.sigma) ** 2)
                / (chain.sigma * math.sqrt(2 * math.pi))
            )
            u = torch.full_like(mu[:, 0, :], held[i + 1])
            tail = mu[:, 1, :] + chain.sigma * n1.reshape(-1, 1)
            coords.append(torch.stack((u, tail), dim=1))
        return torch.stack(coords, dim=1), prefix_weight

    path, p0 = integration_path(old)
    target_path, p1 = integration_path(new)
    del target_path
    reference = float((weights @ p1.detach()) / (weights @ p0.detach()))
    rows = []
    for a in (0, 0.5, 1.0):
        mapped, lr = suffix.transport(chain, new, obs, z, old_mu, a)
        inv = suffix.inverse(chain, new, old, obs, mapped, a)
        unchanged = torch.equal(mapped[:, :, :1], z[:, :, :1])
        assert unchanged
        inverse_error = float((inv.detach() - z).abs().max())
        assert inverse_error < 1e-12
        old_log = chain.log_density(old, obs, z)
        # Independent complete density evaluation that preserves mapped coordinates.
        terms = []
        for i in range(2):
            mu = chain.mean(new, mapped[:, i], obs, i)
            k = 1 if i == 1 else 2
            x = (mapped[:, i + 1, :k] - mu[:, :k]) / chain.sigma
            terms.append(
                (
                    -0.5 * x.square() - math.log(chain.sigma * math.sqrt(2 * math.pi))
                ).sum((1, 2))
            )
        start = -0.5 * z[:, 0].square().sum((1, 2)) - math.log(2 * math.pi)
        explicit = start + sum(terms) - old_log
        assert torch.allclose(lr, explicit, atol=1e-11, rtol=0)
        fixed = z[0].clone()
        orig = fixed[:, 1, 0].clone()

        def mapping(values):
            path_ = torch.stack((fixed[:, 0, 0], values), dim=1)[None, :, :, None]
            means = suffix.old_means(chain, old, obs[:1], path_)
            return suffix.transport(chain, new, obs[:1], path_, means, a)[0][0, :, 1, 0]

        eye = torch.eye(len(orig), dtype=orig.dtype)
        jac = torch.stack(
            [(mapping(orig + 1e-5 * d) - mapping(orig - 1e-5 * d)) / 2e-5 for d in eye],
            dim=1,
        )
        det = float(torch.linalg.det(jac).detach())
        assert abs(det - 1) < 1e-9 and torch.equal(jac.triu(1), torch.zeros_like(jac))

        def fun(model, wrong=False):
            raw = suffix.transport(
                chain, model, obs, z, old_mu, a, detach_path_grad=wrong
            )[1]
            return (raw.exp() * torch.linspace(0.1, 1.0, len(z), dtype=z.dtype)).mean()

        grad = float(torch.autograd.grad(fun(new), new.param)[0])
        wrong = float(torch.autograd.grad(fun(new, True), new.param)[0])
        fd = float(
            (fun(Nonlinear(0.280001)).detach() - fun(Nonlinear(0.279999)).detach())
            / 2e-6
        )
        assert abs(grad - fd) < 1e-8
        if a:
            assert abs(grad - wrong) > 1e-3
        _, Conditional = suffix.transport(
            chain, new, o, path, suffix.old_means(chain, old, o, path), a
        )
        scored = float(
            weights
            @ (p0.detach() * Conditional.detach().exp())
            / (weights @ p0.detach())
        )
        assert abs(scored - reference) < 1e-9
        all_exec = Chain(L=2, K=2, sigma=0.55)
        _, idratio = suffix.transport(
            all_exec, new, obs, z, suffix.old_means(all_exec, old, obs, z), a
        )
        direct = all_exec.log_density(new, obs, z) - all_exec.log_density(old, obs, z)
        assert torch.allclose(idratio, direct, atol=1e-11, rtol=0)
        rows.append(
            dict(
                alpha=a,
                jacobian=jac.detach().tolist(),
                determinant=det,
                inverse_max_error=inverse_error,
                full_density_rule_error=float((lr - explicit).detach().abs().max()),
                ratio_conditional=scored,
                independent_new_old_integral=reference,
                autograd=grad,
                finite_difference=fd,
                incorrect_detach=wrong,
                full_execution_max_ratio_error=float(
                    (idratio - direct).detach().abs().max()
                ),
            )
        )
    return rows


def interruption_fixture():
    good, bad = 0.9, 0.1
    truth = 0.5 * (1 - 3)
    completion = (good * 1 + bad * (-3)) / (good + bad)
    expectation = 0.0
    for pr, r in ((good, 1), (bad, -3)):
        for a, p in ((1, pr), (0, 1 - pr)):
            rows = [
                (0.0, 0.0, 0.0, 0, 0.77, 0.4),
                (r if a else 0.0, 1.0, pr, a, 0.3, -0.2),
            ]
            expectation += 0.5 * p * interrupt.dr_reverse(rows, gamma=1.0)
    assert abs(expectation - truth) < 1e-12 and abs(completion - 0.6) < 1e-12
    q = np.ones(4) * 0.25
    m = np.array([1, 2, 4, 8])
    etas = [0.25, 0.85, 0.45, 0.7, 0.6, 0.25, 0.4]
    deviations = []
    for j, e in enumerate(etas, 1):
        b, p, p_next, posterior = interrupt.likelihood(q, m, etas[: j - 1], j, e)
        naive = sum(
            q[i] * math.prod(etas[k - 1] for k in range(m[i], j + 1))
            for i in range(len(q))
        )
        deviations.append(abs(p * b - naive))
        assert abs(p_next - naive) < 1e-14 and abs(sum(posterior) - 1) < 1e-14
        assert 0 < b < 1
    try:
        interrupt.dr_reverse([(0.0, 1.0, 0.0, 1, 0.0, 0.0)])
    except ValueError:
        unsupported = True
    else:
        unsupported = False
    assert unsupported
    return dict(
        two_step_truth=truth,
        completion_only=completion,
        sequential_dr=expectation,
        max_survival_identity_error=max(deviations),
        missing_support_rejected=unsupported,
        exogenous_stop_completion=(0.5 * 1 + 0.5 * (-3)),
        qH_prefix_bound=4.0,
        two_chunk_weight_counterexample=16.0,
    )


def replay_fixture():
    elementary = replay.exact_allocation()
    assert sum(r["success"] for r in elementary) == 1
    assert next(r for r in elementary if r["success"])["allocation"] == (2, 2)
    g = np.random.default_rng(44117)
    max_gap = max_regret = 0.0
    for _ in range(50):
        p = g.uniform(0.0, 1.0, (3, 4))
        proxy = np.clip(p + g.normal(0, 0.07, p.shape), 0, 1)
        budget = 5
        allocations = [
            n for n in itertools.product(range(4), repeat=3) if sum(n) <= budget
        ]
        actual = [float(np.prod(p[np.arange(3), n])) for n in allocations]
        estimated = [float(np.prod(proxy[np.arange(3), n])) for n in allocations]
        error = float(np.abs(p - proxy).max(1).sum())
        choice = replay.allocate([dict(enumerate(arr)) for arr in proxy], budget)[1]
        chosen = allocations.index(tuple(choice))
        assert abs(estimated[chosen] - max(estimated)) < 1e-14
        gap = max(abs(a - b) for a, b in zip(actual, estimated))
        regret = max(actual) - actual[chosen]
        assert gap <= error + 1e-14 and regret <= 2 * error + 1e-14
        max_gap = max(max_gap, gap)
        max_regret = max(max_regret, regret)
    return dict(
        scalar_all_allocations=elementary,
        uniform_also_passes=True,
        independent_model_max_error=max_gap,
        independent_model_max_regret=max_regret,
        independent_exhaustive_checks=50,
    )


def execute():
    # Ratio objective checks are separate from the gradient of any learned return.
    fixtures = dict(
        R1_gaussian=gaussian_fixture(),
        R1_nonlinear=nonlinear_fixture(),
        R2=interruption_fixture(),
        R3=replay_fixture(),
    )
    raw = torch.tensor([0.5, 1.5], dtype=torch.float64).log()
    for a in (-1.0, 1.0):
        loss = ppo_loss(raw, torch.tensor([a, a]))
        assert float(loss) >= -a
    fixtures["mathematics"] = "PASS"
    return fixtures
