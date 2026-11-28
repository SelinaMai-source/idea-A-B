"""Paired nonlinear gradient diagnostics at a fixed linearized policy direction."""

from dataclasses import replace
import copy
import math
import time
import torch
from torch import nn
from psr.samplers.strict import Chain, candidate_log_density, weighted_log_ratio
from .common import C, CKPT, OUT, TERMINAL, write, write_csv, rss_mb
from .learn import actor
from .posterior import INITIAL, Kernel, candidates
from .tasks import T1_reward, contexts


class Score(nn.Module):
    def __init__(self, net, chain):
        super().__init__()
        self.net, self.chain = net, chain

    def forward(self, obs, states, weights, old_lp, adv):
        ll = candidate_log_density(
            self.chain, self.net, obs[None], states[None], TERMINAL
        )[0]
        r = weighted_log_ratio(ll - old_lp, weights).exp()
        return torch.minimum(adv * r, adv * r.clamp(0.8, 1.2))


def diagnostic(score, new_params, obs, states, weights, old_lp, adv):
    def objective(params, o, z, w, d, a):
        return torch.func.functional_call(score, params, (o, z, w, d, a))

    grad, val = torch.func.vmap(
        torch.func.grad_and_value(objective),
        in_dims=(None, 0, 0, 0, 0, 0),
        chunk_size=16,
    )(new_params, obs, states, weights, old_lp, adv)
    return torch.cat(
        [x.flatten(1) for x in grad.values()], 1
    ).detach().double(), val.detach()


def execute():
    all_rows = []
    start = time.perf_counter()
    chain = Chain()
    n = C["nonlinear_outer_draws"]
    cases = {}
    for case in ["random", "bc"]:
        torch.manual_seed(51331)
        old = actor("T1").requires_grad_(False).eval()
        if case == "bc":
            old.load_state_dict(
                torch.load(CKPT / "bc_flow.pt", map_location="cpu", weights_only=False)[
                    "actor"
                ]
            )
        obs = contexts(n, torch.Generator().manual_seed(43122))
        trace, _ = chain.sample(old, obs, torch.Generator().manual_seed(13755))
        adv = T1_reward(obs, trace[:, -1]).double()
        adv = adv - adv.mean()
        # Scale a pre-drawn parameter direction by its RMS transition drift.
        new = copy.deepcopy(old).requires_grad_(True)
        gen = torch.Generator().manual_seed(5313)
        directions = [torch.randn(p.shape, generator=gen) for p in new.parameters()]
        with torch.no_grad():
            for p, d in zip(new.parameters(), directions):
                p.add_(0.001 * d)
            delta = torch.cat(
                [
                    (
                        chain.mean(new, trace[:, l], obs, l)
                        - chain.mean(old, trace[:, l], obs, l)
                    ).flatten(1)
                    for l in range(chain.L)
                ],
                1,
            )
            initial_kl = float((delta / chain.sigma).square().sum(1).mean() / 2)
            scale = math.sqrt(0.1 / max(initial_kl, 1e-20))
            for p, ref, d in zip(new.parameters(), old.parameters(), directions):
                p.copy_(ref + 0.001 * scale * d)
        score = Score(new, chain)
        old_params = {"net." + k: v.detach() for k, v in old.named_parameters()}
        new_params = {k: v.detach() for k, v in score.named_parameters()}
        proj = torch.cat([x.flatten() for x in directions]).double()
        proj /= proj.norm()
        settings = [
            Kernel(TERMINAL, M=1),
            *INITIAL,
            Kernel("long_reference", 0.5, guide="full", M=48),
        ]
        cases[case] = (old, obs, trace, adv, score, old_params, new_params, proj)
        for kernel in settings:
            all_rows.extend(measure(case, kernel, cases[case]))

    def gain(name):
        ratios = []
        for case in cases:
            rows = {
                x["method"]: x
                for x in all_rows
                if x["case"] == case and x["joint_kl_target"] == 0
            }
            ratios.append(
                1
                - rows[name]["gradient_trace_cov"]
                / rows[TERMINAL]["gradient_trace_cov"]
            )
        return sum(ratios) / len(ratios)

    valid = lambda k: any(
        r["method"] == k.name and (r["acceptance"] or 0) > 0 for r in all_rows
    )
    A = max(
        (k for k in INITIAL if k.block != "global" and valid(k)),
        key=lambda k: gain(k.name),
    )
    B = max((k for k in INITIAL if k.guide and valid(k)), key=lambda k: gain(k.name))
    Csoft = next(k for k in INITIAL if k.name == "global_soft")
    leaders = sorted([A, B, Csoft], key=lambda k: gain(k.name), reverse=True)
    for kernel in leaders[:2]:
        for m in [2, 8]:
            for case, args in cases.items():
                all_rows.extend(
                    measure(
                        case, replace(kernel, name=f"{kernel.name}_m{m}", M=m), args
                    )
                )
    combos = []
    for kernel, name in [(A, "A_C"), (B, "B_C")]:
        for fork in ["hard", "soft"]:
            spec = replace(kernel, name=name + "_" + fork, fork=fork)
            combos.append(spec)
            for case, args in cases.items():
                all_rows.extend(measure(case, spec, args))
    # Report paired comparisons with chain-reference Monte Carlo limitations.
    for row in all_rows:
        ref = DETAILS[(row["case"], "long_reference", row["joint_kl_target"])]
        g, val = DETAILS[(row["case"], row["method"], row["joint_kl_target"])]
        diff = g - ref[0]
        dv = val - ref[1]
        row["reference_gradient_mean_gap_norm"] = float(diff.mean(0).norm())
        row["reference_projected_mean_gap"] = float(
            (diff @ cases[row["case"]][-1]).mean()
        )
        row["reference_projected_gap_se"] = float(
            (diff @ cases[row["case"]][-1]).std() / math.sqrt(n)
        )
        row["reference_value_gap"] = float(dv.mean())
        row["reference_value_gap_se"] = float(dv.std() / math.sqrt(n))
    DETAILS.clear()
    write_csv(OUT / "component_screen.csv", all_rows)
    write(
        "component_selection.json",
        dict(
            singletons=[k.__dict__ for k in [A, B, Csoft]],
            combos=[k.__dict__ for k in combos],
            relative_trace_cov_reduction={k.name: gain(k.name) for k in INITIAL},
            prespecified_M_sweep=[k.name for k in leaders[:2]],
            seconds=time.perf_counter() - start,
            selection_rule="mean relative full-gradient trace covariance reduction at old=new across random and BC; require nonzero acceptance for A/B. C soft is screened paired with hard.",
            long_reference="48 correlated guide-MH states per fixed outer draw. Finite and noisy. Paired differences use independent outer draws; exact only for linear reference.",
        ),
    )
    print("Nonlinear shortlist", A.name, B.name, Csoft.name, flush=True)


DETAILS = {}


def measure(case, kernel, args):
    old, obs, trace, adv, score, old_params, new_params, proj = args
    chain = score.chain
    states, weights, stats = candidates(
        chain, old, obs, trace, kernel, torch.Generator().manual_seed(51721)
    )
    n, m = weights.shape
    # Hard-fork scoring avoids rejected proposals. Group by accepted count for
    # equal shape vmap batches, and restore the original outer draw order.
    groups = []
    if kernel.fork == "hard":
        for count in range(1, m + 1):
            idx = (weights.count_nonzero(1) == count).nonzero().flatten()
            if len(idx):
                mask = weights[idx] > 0
                groups.append(
                    (
                        idx,
                        states[idx][mask].reshape(len(idx), count, *states.shape[2:]),
                        weights[idx][mask].reshape(len(idx), count),
                    )
                )
    else:
        groups = [(torch.arange(n), states, weights)]
    begin = time.perf_counter()
    cached = [
        (idx, s, w, candidate_log_density(chain, old, obs[idx], s, TERMINAL))
        for idx, s, w in groups
    ]
    density = time.perf_counter() - begin
    rows = []
    for kl, params in [(0, old_params), (0.1, new_params)]:
        t = time.perf_counter()
        full_grad = torch.empty(n, len(proj), dtype=torch.float64)
        vals = torch.empty(n, dtype=torch.float64)
        ratio = torch.empty(n, dtype=torch.float64)
        for idx, s, w, lp in cached:
            g, v = diagnostic(score, params, obs[idx], s, w, lp, adv[idx])
            full_grad[idx] = g
            vals[idx] = v
            with torch.no_grad():
                ref = old if kl == 0 else score.net
                ratio[idx] = weighted_log_ratio(
                    candidate_log_density(chain, ref, obs[idx], s, TERMINAL) - lp, w
                ).exp()
        took = time.perf_counter() - t
        projected = full_grad @ proj
        variance = full_grad.var(0).sum().item()
        DETAILS[(case, kernel.name, kl)] = (full_grad, vals)
        rows.append(
            dict(
                case=case,
                method=kernel.name,
                M=kernel.M,
                joint_kl_target=kl,
                outer_draws=n,
                gradient_trace_cov=variance,
                projected_gradient_variance=projected.var().item(),
                projected_gradient_mean=projected.mean().item(),
                value=vals.mean().item(),
                clip_fraction=((ratio < 0.8) | (ratio > 1.2)).double().mean().item(),
                old_equals_new_max_ratio_error=(ratio - 1).abs().max().item()
                if kl == 0
                else None,
                density_seconds=density,
                gradient_probe_seconds=took,
                variance_times_measured_probe_cost=variance
                * (density + took + stats["posterior_seconds"]),
                peak_rss_mb=rss_mb(),
                old_density_forward_batches=4 * len(cached),
                gradient_forward_batches=4
                * sum(math.ceil(len(group[0]) / 16) for group in cached),
                gradient_backward_batches=sum(
                    math.ceil(len(group[0]) / 16) for group in cached
                ),
                ratio_diagnostic_forward_batches=4 * len(cached),
                scored_candidates=int(weights.count_nonzero()),
                **stats,
            )
        )
    return rows
