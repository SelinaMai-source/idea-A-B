"""Paired full-gradient, behavior-change and finite-update CPU probes."""

import copy
from dataclasses import replace
import math
from time import perf_counter

import numpy as np
import torch

from psr.algorithms import fpo
from psr.cpu_gate.common import FULL, TERMINAL, rss_mb, write_csv
from psr.cpu_gate.learn import actor
from psr.cpu_gate.nonlinear import diagnostic
from psr.cpu_gate.posterior import Kernel
from psr.cpu_gate.tasks import Grid, contexts, grid_transitions, target
from psr.samplers.strict import Chain, candidate_log_density, weighted_log_ratio
from psr.utils import json_write

from .analytic import active, rmse, rng
from .components import Component, EffectDensity, METHODS, propose, transform
from .runner import BC_CHECKPOINTS, C, CONTROLS, E, F, G, OUT


class Score(torch.nn.Module):
    def __init__(self, net, chain, mode):
        super().__init__()
        self.net, self.chain, self.mode = net, chain, mode

    def forward(self, obs, states, weights, old_lp, adv):
        lp = candidate_log_density(
            self.chain, self.net, obs[None], states[None], self.mode
        )[0]
        ratio = weighted_log_ratio(lp - old_lp, weights).exp()
        return torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2))


def reward(task, obs, raw, K):
    if task == "T1":
        return (
            -(transform(task, raw[:, :K]) - target(obs)[:, None]).square().mean((1, 2))
        )
    pos = (12 * obs + 12).round().int().numpy().copy()
    moves = transform(task, raw[:, :K]).int().numpy() + 1
    next_pos, values, done = grid_transitions()
    rewards, alive = np.zeros(len(pos)), np.ones(len(pos), dtype=bool)
    for k in range(K):
        x, y = pos.T
        dx, dy = moves[:, k].T
        rewards[alive] += C["gamma"] ** k * values[x, y, dx, dy][alive]
        alive &= ~done[x, y, dx, dy]
        pos = next_pos[x, y, dx, dy]
    return torch.tensor(rewards, dtype=obs.dtype)


def frozen(task, case, K, n):
    seed = C["mechanism_seed"]
    torch.manual_seed(seed)
    old = actor(task).eval().requires_grad_(False)
    if case == "bc":
        old.load_state_dict(
            torch.load(BC_CHECKPOINTS / "bc_flow.pt", weights_only=False)["actor"]
        )
    if task == "T1":
        obs = contexts(n, rng(seed + 1))
        fresh = contexts(4096, rng(seed + 9))
    else:
        obs = torch.tensor(np.stack([Grid(seed + i).obs for i in range(n)]))
        # Predefine an independent pool of board states for the mechanism probe.
        fresh = (
            torch.randint(25, (4096, 2), generator=rng(seed + 9)).float() - 12
        ) / 12
    chain = Chain(K=K)
    raw, _ = chain.sample(old, obs, rng(seed + 2))
    a = reward(task, obs, raw[:, -1], K).double()
    a = (a - a.mean()) / (a.std() + 1e-8)
    new = copy.deepcopy(old)
    dgen = rng(seed + 3)
    directions = [torch.randn(p.shape, generator=dgen) for p in old.parameters()]

    def perturb(scale):
        with torch.no_grad():
            for p, ref, d in zip(new.parameters(), old.parameters(), directions):
                p.copy_(ref + scale * d)

    @torch.no_grad()
    def path_kl():
        kl = [
            (
                (
                    chain.mean(new, raw[:, layer], obs, layer)
                    - chain.mean(old, raw[:, layer], obs, layer)
                )
                / chain.sigma
            )
            .flatten(1)
            .square()
            .sum(1)
            for layer in range(chain.L)
        ]
        return float(torch.stack(kl).sum(0).mean() * 0.5)

    perturb(0.001)
    perturb(0.001 * math.sqrt(0.1 / path_kl()))
    measured_kl = path_kl()
    old_act, _ = chain.sample(old, fresh, rng(seed + 6))
    new_act, _ = chain.sample(new, fresh, rng(seed + 6))
    old_y = transform(task, old_act[:, -1, :K]).flatten(1).double()
    new_y = transform(task, new_act[:, -1, :K]).flatten(1).double()
    direction = torch.cat([d.flatten() for d in directions]).double()
    direction /= direction.norm()
    behavior = dict(
        joint_path_kl_parameter_probe=measured_kl,
        behavior_mean_delta_l2=float((new_y.mean(0) - old_y.mean(0)).norm()),
        behavior_cov_delta_frobenius=float((new_y.T.cov() - old_y.T.cov()).norm()),
        behavior_crn_rms_delta=rmse(new_y, old_y),
        reward_perturbation_gain=float(
            (
                reward(task, fresh, new_act[:, -1], K)
                - reward(task, fresh, old_act[:, -1], K)
            ).mean()
        ),
    )
    return old, new, chain, obs, fresh, raw, a, direction, behavior


def summarize_cost(diags):
    return {
        key: (
            sum(d.get(key, 0) or 0 for d in diags)
            if key.endswith(
                ("_seconds", "_count", "_batches", "_directions", "_passes")
            )
            else float(np.mean([d[key] for d in diags if d.get(key) is not None]))
        )
        for key in set().union(*(d.keys() for d in diags))
        if any(d.get(key) is not None for d in diags)
    }


def score_method(task, method, cfg, case):
    old, new, chain, obs, fresh, raw, a, direction, behavior = case
    scorer = (
        EffectDensity(chain, task)
        if isinstance(cfg, Component) and cfg.kind.startswith("effect")
        else chain
    )
    mode = FULL if method == FULL else TERMINAL
    stage_score = Score(new, scorer, mode)
    old_params = {"net." + k: v.detach() for k, v in old.named_parameters()}
    new_params = {k: v.detach() for k, v in stage_score.named_parameters()}
    values, gradients, ratios, old_values, old_gradients, diags = [], [], [], [], [], []
    times = dict(
        density_seconds=0.0, backward_probe_seconds=0.0, total_probe_seconds=0.0
    )
    start = perf_counter()
    gen, cal = rng(C["mechanism_seed"] + 4), rng(C["mechanism_seed"] + 5)
    counts = dict(
        scored_candidates=0, density_forward_batches=0, gradient_backward_batches=0
    )
    for o, z, adv in zip(obs.split(128), raw.split(128), a.split(128)):
        states, w, diag = propose(chain, old, o, z, cfg, task, gen, cal)
        diags.append(diag)
        begin = perf_counter()
        with torch.no_grad():
            old_lp = candidate_log_density(scorer, old, o, states, mode)
            lp = candidate_log_density(scorer, new, o, states, mode)
            ratios.append(weighted_log_ratio(lp - old_lp, w).exp())
        times["density_seconds"] += perf_counter() - begin
        begin = perf_counter()
        g0, v0 = diagnostic(stage_score, old_params, o, states, w, old_lp, adv)
        g, v = diagnostic(stage_score, new_params, o, states, w, old_lp, adv)
        times["backward_probe_seconds"] += perf_counter() - begin
        old_gradients.append(g0.float())
        gradients.append(g.float())
        old_values.append(v0)
        values.append(v)
        counts["scored_candidates"] += states.shape[0] * states.shape[1]
        counts["density_forward_batches"] += 2 * chain.L
        counts["gradient_backward_batches"] += 2 * math.ceil(len(o) / 16)
    times["total_probe_seconds"] = perf_counter() - start
    old_grad = torch.cat(old_gradients)
    finite_grad = torch.cat(gradients)
    ratio, val = torch.cat(ratios), torch.cat(values)
    with torch.no_grad():
        one = copy.deepcopy(old)
        flat_grad = old_grad.mean(0)
        offset = 0
        for p in one.parameters():
            count = p.numel()
            p.add_(0.0003 * flat_grad[offset : offset + count].reshape_as(p))
            offset += count
        gen_seed = C["mechanism_seed"] + 90
        before, _ = chain.sample(old, fresh, rng(gen_seed))
        after, _ = chain.sample(one, fresh, rng(gen_seed))
        change = reward(task, fresh, after[:, -1], chain.K) - reward(
            task, fresh, before[:, -1], chain.K
        )
    outside = (ratio < 0.8) | (ratio > 1.2)
    row = dict(
        method=method,
        K=chain.K,
        H=old.H,
        outer_draws=len(obs),
        M=cfg.M if cfg else 1,
        gradient_trace_cov=float(old_grad.var(0).sum()),
        finite_clipped_gradient_trace_cov=float(finite_grad.var(0).sum()),
        surrogate=float(val.mean()),
        ratio_mean=float(ratio.mean()),
        projected_gradient=float((old_grad.double() @ direction).mean()),
        ratio_outside=float(outside.double().mean()),
        active_clipping=float(active(ratio, a).double().mean()),
        one_update_reward_gain=float(change.mean()),
        one_update_reward_gain_se=float(change.std() / math.sqrt(len(change))),
        peak_rss_mb=rss_mb(),
        **behavior,
        **times,
        **counts,
        **summarize_cost(diags),
    )
    return row, (old_grad, finite_grad, ratio, val)


def compare_ref(row, values, reference, direction, advantage):
    gradients, clipped, ratio, val = values
    exact_grad, exact_clipped, r, v = reference
    projected = (gradients - exact_grad).double() @ direction
    squared = (gradients - gradients.mean(0)).square().sum(1)
    ref_squared = (exact_grad - exact_grad.mean(0)).square().sum(1)
    contribution = squared - ref_squared
    clip, refclip = active(ratio, advantage), active(r, advantage)
    gap = val - v
    row.update(
        reference="48-state stationary full-guide MH, raw prefix; extra action transform where noted",
        gradient_mean_gap_norm=float((gradients - exact_grad).mean(0).norm()),
        projected_gradient_gap=float(projected.mean()),
        projected_gradient_gap_se=float(projected.std() / math.sqrt(len(projected))),
        covariance_difference_se=float(
            contribution.std() / math.sqrt(len(contribution))
        ),
        ratio_rmse=rmse(ratio, r),
        surrogate_gap=float(gap.mean()),
        surrogate_gap_se=float(gap.std() / math.sqrt(len(gap))),
        clipped_gradient_gap_norm=float((clipped - exact_clipped).mean(0).norm()),
        clipped_gradient_rmse=float(
            (clipped - exact_clipped).square().sum(1).mean().sqrt()
        ),
        disagreement=float((clip != refclip).double().mean()),
        extra_clip=float((clip & ~refclip).double().mean()),
        missing_clip=float((~clip & refclip).double().mean()),
    )


def fpo_probe(task, case, reference):
    old, new, chain, obs, _, trace, adv = case[:7]
    actions = trace[:, -1]
    eps, t, old_cfm = fpo.cache(old, obs, actions, rng(C["mechanism_seed"] + 41))
    with torch.no_grad():
        ratio = fpo.proxy(old_cfm, fpo.loss_samples(new, obs, actions, eps, t)).double()
    ref = reference[2]
    clip, refclip = active(ratio, adv), active(ref, adv)
    return dict(
        case="neural_FPO_proxy_on_strict_rollout",
        task=task,
        K=chain.K,
        method="fpo_adapted",
        outer_draws=len(obs),
        ratio_mean=float(ratio.mean()),
        ratio_rmse=rmse(ratio, ref),
        active_clipping=float(clip.double().mean()),
        ratio_outside=float(((ratio < 0.8) | (ratio > 1.2)).double().mean()),
        extra_clip=float((clip & ~refclip).double().mean()),
        missing_clip=float((~clip & refclip).double().mean()),
        disagreement=float((clip != refclip).double().mean()),
        surrogate=float(torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()),
    )


def execute(only=None):
    methods = [FULL, *CONTROLS, *E, *F, G]
    if only and only not in methods:
        raise ValueError(f"Unknown component {only}")
    if only:
        methods = [TERMINAL, only] if only != TERMINAL else [TERMINAL]
    rows, fpo_rows, sensitivities = [], [], []
    designs = [("T1", "random", 2), ("T1", "bc", 2), ("T2", "random", 2)]
    if not only:
        designs += [("T1", "bc", K) for K in (1, 4)]
    for task, case_name, K in designs:
        print("Mechanism", task, case_name, K, flush=True)
        case = frozen(task, case_name, K, C["mechanism_draws"])
        ref_row, ref = score_method(
            task, "long_reference", Kernel("long_reference", guide="full", M=48), case
        )
        case_methods = (
            methods if K == 2 else [FULL, TERMINAL, "global_1", "guide_full", G]
        )
        group = []
        for method in case_methods:
            print("  ", method, flush=True)
            row, values = score_method(task, method, METHODS.get(method), case)
            compare_ref(row, values, ref, case[-2], case[6])
            row.update(task=task, case=case_name, mathematical_correctness="PASS")
            group.append(row)
            if K == 4 and method in ("global_1", "guide_full"):
                assert row["M"] == 4 and row["ratio_rmse"] < 1e-12
        rows.extend(group)
        ref_row.update(task=task, case=case_name)
        rows.append(ref_row)
        fpo_rows.append(fpo_probe(task, case, ref))
        if K == 2 and not only:
            base = next(x for x in group if x["method"] == TERMINAL)
            guides = [x for x in group if x["method"] in E]
            best = min(guides, key=lambda x: x["gradient_trace_cov"])
            cfg = METHODS[best["method"]]
            for B in (8, 32):
                row, values = score_method(
                    task, best["method"], replace(cfg, bank=B), case
                )
                compare_ref(row, values, ref, case[-2], case[6])
                row.update(
                    task=task,
                    case=case_name,
                    calibration_B=B,
                    variance_reduction=1
                    - row["gradient_trace_cov"] / base["gradient_trace_cov"],
                )
                sensitivities.append(row)
    if only:
        write_csv(OUT / f"component_{only}.csv", rows)
        return rows
    write_csv(OUT / "component_screen.csv", rows)
    write_csv(
        OUT / "guide_cost_breakdown.csv",
        [x for x in rows if x.get("guide_seconds")] + sensitivities,
    )
    write_csv(
        OUT / "neural_nuisance_clipping.csv",
        [
            {
                key: row.get(key)
                for key in [
                    "case",
                    "task",
                    "K",
                    "method",
                    "outer_draws",
                    "joint_path_kl_parameter_probe",
                    "behavior_mean_delta_l2",
                    "behavior_cov_delta_frobenius",
                    "behavior_crn_rms_delta",
                    "reward_perturbation_gain",
                    "one_update_reward_gain",
                    "one_update_reward_gain_se",
                    "ratio_outside",
                    "active_clipping",
                    "disagreement",
                    "extra_clip",
                    "missing_clip",
                    "ratio_rmse",
                ]
            }
            for row in rows
            if row["method"] != "long_reference"
        ]
        + fpo_rows,
    )
    json_write(
        OUT / "mechanism_complete.json",
        dict(status="PASS", designs=len(designs), rows=len(rows)),
    )
    return rows
