"""Independent analytic toy; all uncertainty units are independent old rollouts."""

import math
import time
import csv
import numpy as np
import torch
from psr.utils import ROOT, json_write


def main(output_dir=None):
    from pathlib import Path

    output_dir = Path(output_dir) if output_dir else ROOT / "results"
    torch.set_num_threads(4)
    torch.manual_seed(20261128)
    N = 200000
    v = torch.randn(N, dtype=torch.float64)
    y = v + torch.randn(N, dtype=torch.float64)
    methods = {
        "full_joint": y * v,
        "terminal_only": y * v,
        "all_step_prefix_mask": torch.zeros(N, dtype=torch.float64),
        "exact_marginal": y * y / 2,
    }
    out = {"N": N, "seed": 20261128, "gradient": {}}
    theta = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    # Fixed physical samples: differentiate the actual toy log densities.
    suffix_logp = torch.distributions.Normal(theta, 1.0).log_prob(v)
    prefix_logp = torch.distributions.Normal(v, 1.0).log_prob(y)
    marginal_logp = torch.distributions.Normal(theta, math.sqrt(2)).log_prob(y)
    score_means = {}
    for name, density in [
        ("full_joint", suffix_logp + prefix_logp),
        ("terminal_only", suffix_logp + prefix_logp),
        ("all_step_prefix_mask", prefix_logp + 0 * theta),
        ("exact_marginal", marginal_logp),
    ]:
        score_means[name] = torch.autograd.grad(
            (y * density).mean(), theta, retain_graph=True
        )[0].item()
        assert abs(score_means[name] - methods[name].mean().item()) < 1e-12
    out["autograd_score_means"] = score_means
    for name, x in methods.items():
        mean = x.mean().item()
        var = x.var().item()
        se = math.sqrt(var / N)
        out["gradient"][name] = {
            "mean": mean,
            "variance": var,
            "mean_95_mc_interval": [mean - 1.96 * se, mean + 1.96 * se],
            "target_mean": 0 if name == "all_step_prefix_mask" else 1,
            "target_variance": {
                "full_joint": 3,
                "terminal_only": 3,
                "all_step_prefix_mask": 0,
                "exact_marginal": 2,
            }[name],
        }
        assert abs(mean - out["gradient"][name]["target_mean"]) < 5 * se + 1e-12
        assert abs(var - out["gradient"][name]["target_variance"]) < 0.10
    # Simultaneous stationary targets; original v conditional on y is already posterior.
    rho = 0.15
    delta = 0.3
    M = 4
    vs = v.clone()
    states = [vs.clone()]
    accs = []

    def loglik(x):
        return -0.5 * (y - x) ** 2

    ll = loglik(vs)
    for _ in range(M - 1):
        p = math.sqrt(1 - rho * rho) * vs + rho * torch.randn_like(vs)
        pl = loglik(p)
        accept = torch.rand(N, dtype=torch.float64).log() < torch.minimum(
            torch.zeros_like(ll), pl - ll
        )
        vs = torch.where(accept, p, vs)
        ll = torch.where(accept, pl, ll)
        states.append(vs.clone())
        accs.append(accept.double().mean().item())
    s = torch.stack(states, 1)
    res = s - y[:, None] / 2
    ratios = (delta * s - delta**2 / 2).exp().mean(1)
    exact = (delta * y / 2 - delta**2 / 4).exp()
    err = ratios - exact
    se = err.std().item() / math.sqrt(N)
    out["posterior"] = {
        "rho": rho,
        "M": M,
        "acceptance": np.mean(accs).item(),
        "standardized_residual_mean": float((res * math.sqrt(2)).mean()),
        "conditional_residual_variance": float(res.var()),
        "target_variance": 0.5,
        "ratio_mean_error": float(err.mean()),
        "ratio_error_95_mc_interval": [
            float(err.mean() - 1.96 * se),
            float(err.mean() + 1.96 * se),
        ],
        "ratio_rmse": float(err.square().mean().sqrt()),
        "note": "M=4 correlated stationary states; no per-chain ESS claim.",
    }
    assert (
        abs(res.mean()) < 0.01
        and abs(res.var() - 0.5) < 0.015
        and abs(err.mean()) < 5 * se
    )
    out["psr_gradient"] = {}
    for m in [1, 2, 4]:
        g = y * s[:, :m].mean(1)
        out["psr_gradient"][str(m)] = {
            "mean": g.mean().item(),
            "variance": g.var().item(),
        }
    # Fixed scalar y targets; separately measure long-chain cost and correlated MC uncertainty.
    long = []
    start = time.perf_counter()
    for target in [-2.0, 0.0, 2.0]:
        ns = 12000
        burn = 2000
        g = np.random.default_rng(20261128 + int(target) + 2)
        x = g.normal(target / 2, math.sqrt(0.5))
        samples = []
        accepted = 0
        for i in range(ns + burn):
            p = math.sqrt(1 - rho * rho) * x + rho * g.normal()
            la = min(0.0, -0.5 * (target - p) ** 2 + 0.5 * (target - x) ** 2)
            if np.log(g.uniform()) < la:
                x = p
                accepted += 1
            if i >= burn:
                samples.append(x)
        x = np.array(samples)
        xc = x - x.mean()
        ac = np.correlate(xc, xc, mode="full")[ns - 1 : ns + 1000] / np.dot(xc, xc)
        # Initial positive paired sequence estimate, scalar probe V only.
        tau = 1.0
        for j in range(1, len(ac) - 1, 2):
            pair = ac[j] + ac[j + 1]
            if pair < 0:
                break
            tau += 2 * pair
        ess = ns / tau
        long.append(
            {
                "target_y": target,
                "samples": ns,
                "burn_in": burn,
                "mean": float(x.mean()),
                "variance": float(x.var(ddof=1)),
                "target_mean": target / 2,
                "target_variance": 0.5,
                "scalar_ESS": float(ess),
                "mean_mc_se": float(x.std(ddof=1) / np.sqrt(ess)),
                "acceptance": accepted / (ns + burn),
                "autocorrelation": ac[:101].tolist(),
            }
        )
        assert abs(x.mean() - target / 2) < 6 * x.std(ddof=1) / np.sqrt(ess)
    out["long_chains"] = long
    out["long_chain_wall_seconds"] = time.perf_counter() - start
    # Conditional identity at fixed Y, not merely an unconditional mean-ratio test.
    conditional = []
    for target in [-2.0, -1.0, 0.0, 1.0, 2.0]:
        count = 50000
        x = target / 2 + torch.randn(count, dtype=torch.float64) / math.sqrt(2)
        ratios = [torch.exp(delta * x - delta**2 / 2)]
        for _ in range(3):
            prop = math.sqrt(1 - rho * rho) * x + rho * torch.randn_like(x)
            la = torch.minimum(
                torch.zeros_like(x),
                -0.5 * (target - prop).square() + 0.5 * (target - x).square(),
            )
            accept = torch.rand(count, dtype=torch.float64).log() < la
            x = torch.where(accept, prop, x)
            ratios.append(torch.exp(delta * x - delta**2 / 2))
        estimate = torch.stack(ratios, 1).mean(1)
        true_ratio = math.exp(delta * target / 2 - delta**2 / 4)
        mean = estimate.mean().item()
        se = estimate.std().item() / math.sqrt(count)
        assert abs(mean - true_ratio) < 5 * se
        conditional.append(
            {
                "target_y": target,
                "independent_outer_samples": count,
                "M": 4,
                "ratio_mean": mean,
                "analytic_marginal_ratio": true_ratio,
                "mean_95_mc_interval": [mean - 1.96 * se, mean + 1.96 * se],
            }
        )
    out["fixed_target_ratio_checks"] = conditional
    json_write(output_dir / "toy.json", out)
    with open(output_dir / "toy_gradients.csv", "w") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["method", "mean", "variance", "target_mean", "target_variance"],
        )
        w.writeheader()
        for name, d in out["gradient"].items():
            w.writerow({"method": name, **{k: d[k] for k in w.fieldnames[1:]}})
    print(__import__("json").dumps(out["gradient"], indent=2))
    print(out["posterior"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir")
    main(parser.parse_args().output_dir)
