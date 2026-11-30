"""Frozen-state finite-M cost and tightening, outside the training matrix."""

import copy
from dataclasses import replace
from time import perf_counter

import torch

from psr.cpu_gate.common import TERMINAL
from psr.cpu_gate_v2.components import METHODS, propose
from psr.samplers.strict import candidate_log_density
from .common import C, csv_save, read, rng
from .neural import CHAIN, Problem, collect
from .objectives import constraint
from .runner import Run


def execute():
    backend = read("posterior_backend.json")["chosen"]
    rows = []
    for seed in C["development_seeds"]:
        setup = Problem(
            Run("mechanism", "T1", TERMINAL, seed, C["development_eval_seed"], 512)
        )
        old = copy.deepcopy(setup.actor).requires_grad_(False)
        new = copy.deepcopy(old)
        noise = rng(seed + 198438)
        with torch.no_grad():
            for parameter in new.parameters():
                parameter.add_(0.001 * torch.randn(parameter.shape, generator=noise))
        batch, _ = collect(setup, old, 512)
        obs, _, trace, *_ = batch
        configs = [(backend, 1), (backend, 4), (backend, 8)]
        alternate = "shared_rank8" if backend == "global_1" else "global_1"
        configs.append((alternate, 4))
        for name, M in configs:
            mark = perf_counter()
            cfg = replace(METHODS[name], M=M)
            states, _, diag = propose(
                CHAIN, old, obs, trace, cfg, "T1", rng(seed + 488), rng(seed + 532)
            )
            with torch.no_grad():
                logs = candidate_log_density(
                    CHAIN, new, obs, states, TERMINAL
                ) - candidate_log_density(CHAIN, old, obs, states, TERMINAL)
            end = perf_counter() - mark
            bound = float(constraint(logs, True))
            joint = float(constraint(logs, False))
            rows.append(
                dict(
                    seed=seed,
                    backend=name,
                    M=M,
                    conditioning="U",
                    samples=len(obs),
                    B_M=bound,
                    mean_log_constraint=joint,
                    tightening=joint - bound,
                    wall_seconds=end,
                    acceptance=diag.get("acceptance"),
                    posterior_seconds=diag.get("posterior_seconds", 0.0),
                )
            )
    csv_save("finite_M_neural.csv", rows)
    return rows


def exact_density_audit():
    """Independent multivariate normal check and finite conditional ratio error."""
    import math
    from . import p1

    n = 4096
    random = rng(78321)
    cases = torch.rand((n, 2), generator=random, dtype=p1.DT) * 2 - 1
    old, new = p1.Actor(), p1.Actor()
    with torch.no_grad():
        new.weight.copy_(
            torch.tensor([[0.10, 0.06], [0.02, -0.05], [-0.03, 0.07]], dtype=p1.DT)
        )
    raw, _ = p1.CHAIN.sample(old, cases, random)
    raw = raw.flatten(1)
    laws = p1.Laws()
    design = p1.features(cases)
    results = []
    with torch.no_grad():
        for name, law in laws.laws.items():
            idx = law.index
            x = raw[:, idx]
            expected_mean = design @ new.weight @ laws.drift[idx].T
            cov = laws.cov[idx][:, idx]
            exact = torch.distributions.MultivariateNormal(
                expected_mean, covariance_matrix=cov
            ).log_prob(x)
            old_exact = torch.distributions.MultivariateNormal(
                torch.zeros_like(expected_mean), covariance_matrix=cov
            ).log_prob(x)
            whiten = law.whiten(raw)
            kernel = law.score(whiten, design, new.weight)
            log_density = (
                kernel
                - 0.5 * len(idx) * math.log(2 * math.pi)
                - torch.log(law.lower.diagonal()).sum()
            )
            log_ratio = kernel - law.score(whiten, design, old.weight)
            assert torch.max((log_density - exact).abs()) < 1e-10
            assert torch.max((log_ratio - (exact - old_exact)).abs()) < 1e-10
            results.append(
                dict(
                    variable=name,
                    kind="analytic parity",
                    samples=n,
                    density_max_abs_error=float((log_density - exact).abs().max()),
                    log_ratio_max_abs_error=float(
                        (log_ratio - (exact - old_exact)).abs().max()
                    ),
                )
            )
        short = laws.laws["U"]
        long = laws.laws["X"]
        t = short.whiten(raw)
        ratio = (
            short.score(t, design, new.weight) - short.score(t, design, old.weight)
        ).exp()
        for m in (1, 4, 8):
            sampled = laws.posterior(old, cases, raw, rng(48352), m)
            v = long.whiten(sampled)
            predicted = (
                (
                    long.score(v, design[:, None], new.weight)
                    - long.score(v, design[:, None], old.weight)
                )
                .exp()
                .mean(1)
            )
            error = predicted - ratio
            results.append(
                dict(
                    variable="U",
                    kind="conditional IID ratio",
                    samples=n,
                    M=m,
                    mean_ratio_error=float(error.mean()),
                    mc_se=float(error.std() / n**0.5),
                    ratio_RMSE=float(error.square().mean().sqrt()),
                )
            )
    csv_save("exact_density_ratio_audit.csv", results)
    return results
