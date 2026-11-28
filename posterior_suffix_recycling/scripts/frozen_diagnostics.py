"""Mechanism diagnostics on a frozen random network; no robot return claims."""

import copy
import time
import json
import numpy as np
import torch
from psr.models.flow import Actor
from psr.samplers.strict import Chain, log_ratio_average, ppo_loss
from psr.utils import ROOT, json_write


def main():
    torch.set_num_threads(4)
    torch.manual_seed(731)
    a = Actor(hidden=256)
    old = copy.deepcopy(a).requires_grad_(False)
    g = torch.Generator().manual_seed(991)
    pg = torch.Generator().manual_seed(881)
    o = torch.randn(512, 23)
    chain = Chain()
    trace, lp = chain.sample(old, o, g)
    start = time.perf_counter()
    states, d = chain.posterior(old, o, trace, 4, pg)
    posterior_time = time.perf_counter() - start
    with torch.no_grad():
        a.net[-1].weight.add_(0.0001 * torch.randn_like(a.net[-1].weight))
    adv = torch.linspace(-1, 1, len(o))
    rows = []
    for mode, s in [
        ("full_joint_exact", trace[:, None]),
        ("terminal_only_exact", trace[:, None]),
        ("psr_m4", states),
    ]:
        start = time.perf_counter()
        lr, ell = log_ratio_average(
            chain, a, old, o, s, "terminal_only_exact" if mode == "psr_m4" else mode
        )
        loss = ppo_loss(lr, adv)
        a.zero_grad()
        loss.backward()
        elapsed = time.perf_counter() - start
        rows.append(
            {
                "method": mode,
                "loss": loss.item(),
                "density_loss_backward_seconds": elapsed,
                "log_ratio_quantiles": torch.quantile(
                    lr.detach(),
                    torch.tensor([0.0, 0.05, 0.5, 0.95, 1.0], dtype=torch.float64),
                ).tolist(),
                "clip_fraction": ((lr.exp() - 1).abs() > 0.2).float().mean().item(),
                "last_layer_gradient_norm": a.net[-1].weight.grad.norm().item(),
            }
        )
    # Compare batch gradient projections across independent old rollouts, limited to last layer.
    projection = torch.randn_like(a.net[-1].weight)
    projection = projection / projection.norm()
    grad = {k: [] for k in ["full_joint_exact", "terminal_only_exact", "psr_m4"]}
    for i in range(64):
        o = torch.randn(32, 23)
        z, _ = chain.sample(old, o, g)
        s, _ = chain.posterior(old, o, z, 4, pg)
        adv = z[:, -1, :2].sum((-1, -2))
        for mode in grad:
            lr, _ = log_ratio_average(
                chain,
                a,
                old,
                o,
                s if mode == "psr_m4" else z[:, None],
                "terminal_only_exact" if mode == "psr_m4" else mode,
            )
            gg = torch.autograd.grad(ppo_loss(lr, adv), a.net[-1].weight)[0]
            grad[mode].append(float((gg * projection).sum()))
    out = {
        "initialization": "random untrained shared 256x3 flow MLP",
        "observations": "iid Gaussian development inputs; not Robomimic data or policy performance",
        "batch": 512,
        "M": 4,
        "rho": 0.15,
        "sigma": 0.05,
        "posterior": d,
        "posterior_total_seconds": posterior_time,
        "methods": rows,
        "gradient_projection_scope": "One fixed random unit projection of last actor layer weight; 64 independent random batches of 32, same batches paired across estimators. Reward probe=sum final raw prefix, no robot reward. Finite-M clipped estimator, no guaranteed variance improvement.",
        "gradient_projection": {
            k: {
                "mean": float(np.mean(v)),
                "variance": float(np.var(v, ddof=1)),
                "samples": v,
            }
            for k, v in grad.items()
        },
    }
    json_write(ROOT / "results/frozen_diagnostics.json", out)
    print(
        json.dumps(
            {k: v for k, v in out.items() if k != "gradient_projection"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
