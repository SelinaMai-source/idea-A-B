"""Exact Gaussian path laws, posterior references and scalar gradient probes."""

from dataclasses import replace
import math
import time
import torch
from torch import nn
from psr.samplers.strict import Chain
from .common import C, OUT, write_csv, rss_mb
from psr.utils import json_write
from .posterior import INITIAL, BRIDGES, candidates, coordinates, physical


class Linear(nn.Module):
    def __init__(self, matrix, direction):
        super().__init__()
        self.H, self.action_dim = 4, 7
        self.matrix = matrix
        self.direction = direction

    def forward(self, z, t, obs):
        return 4 * ((z.flatten(1) @ self.matrix.T).reshape_as(z) - z)


def laws(matrix, direction, chain):
    D = len(direction)
    basis = torch.eye((chain.L + 1) * D, dtype=direction.dtype)
    blocks = [basis[:D]]
    drift = [torch.zeros_like(direction)]
    for layer in range(chain.L):
        blocks.append(
            matrix @ blocks[-1] + chain.sigma * basis[(layer + 1) * D : (layer + 2) * D]
        )
        drift.append(matrix @ drift[-1] + direction)
    jac = torch.cat(blocks)
    return jac @ jac.T, torch.cat(drift)


def metrics(score, information, weights, reward, delta):
    ell = delta * score - 0.5 * delta**2 * information
    ratio = ell.exp()
    ratio_mean = (ratio * weights).sum(1)
    score_mean = (ratio * (score - delta * information) * weights).sum(1)
    unclipped = reward * ratio_mean
    value = torch.minimum(unclipped, reward * ratio_mean.clamp(0.8, 1.2))
    grad = reward * score_mean * (unclipped <= reward * ratio_mean.clamp(0.8, 1.2))
    return (
        value,
        grad,
        ((ratio_mean < 0.8) | (ratio_mean > 1.2)).double().mean().item(),
        ratio_mean,
    )


def execute(output=OUT):
    start = time.perf_counter()
    g = torch.Generator().manual_seed(22319)
    dt = torch.float64
    Q = torch.linalg.qr(torch.randn(14, 14, generator=g, dtype=dt)).Q
    w = torch.randn(14, generator=g, dtype=dt)
    w /= w.norm()
    zero = torch.zeros_like(Q)
    coupling = torch.cat((torch.cat((zero, Q), 1), torch.cat((Q.T, zero), 1)))
    reward_vector = torch.randn(14, generator=g, dtype=dt)
    reward_vector /= reward_vector.norm()
    chain = Chain()
    N = C["linear_outer_draws"]
    obs = torch.zeros(N, 1, dtype=dt)
    headroom, summary = [], []
    max_score_error = max_guide_error = max_conditional_error = max_kl_error = (
        max_variance_identity_error
    ) = 0.0
    D_gate = 0
    final_checks = []
    for c in [0.0, 0.05, 0.2]:
        mat = 0.75 * torch.eye(28, dtype=dt) + c * coupling
        for name, d in [
            ("tail", torch.cat((w * 0, w))),
            ("shared", torch.cat((Q @ w, w)) / math.sqrt(2)),
        ]:
            old = Linear(mat, d)
            raw, _ = chain.sample(old, obs, g)
            cov, drift = laws(mat, d, chain)
            raw_flat = raw.flatten(1)
            index = {
                "full_joint": torch.arange(140),
                "terminal_only": torch.arange(126),
                "partial_oracle": torch.cat(
                    [torch.arange(28 * layer, 28 * layer + 14) for layer in range(5)]
                ),
                "final_oracle": torch.arange(112, 126),
            }
            models = {}
            reward = raw_flat[:, index["final_oracle"]] @ reward_vector
            reward_var = reward_vector @ cov[112:126, 112:126] @ reward_vector
            d_reward = reward_vector @ drift[112:126]
            for key, idx in index.items():
                sub = cov[idx][:, idx]
                coef = torch.linalg.solve(sub, drift[idx])
                info = float(coef @ drift[idx])
                score = raw_flat[:, idx] @ coef
                grad = score * reward
                var = float(reward_var * info + d_reward.square())
                models[key] = (info, score[:, None], var, idx, coef)
                headroom.append(
                    dict(
                        coupling=c,
                        direction=name,
                        estimator=key,
                        score_fisher=info,
                        analytic_gradient=float(d_reward),
                        analytic_variance=max(0.0, var),
                        mc_mean=grad.mean().item(),
                        mc_mean_se=grad.std().item() / math.sqrt(N),
                        mc_variance=grad.var().item(),
                        outer_draws=N,
                    )
                )
                assert (
                    abs(grad.mean() - d_reward) < 6 * grad.std() / math.sqrt(N) + 1e-9
                )
                assert abs(grad.var() - var) < 0.20 * var + 1e-9
            term, part, final = [
                models[k][2]
                for k in ["terminal_only", "partial_oracle", "final_oracle"]
            ]
            gp, gf = 1 - part / term, 1 - final / term
            if c > 0 and gp <= 0.10 and gf >= 0.25 and gf - gp >= 0.15:
                D_gate += 1
            for row in headroom[-4:]:
                row.update(Gp=gp, Gf=gf)
            i_term, term_score, _, term_ix, term_coef = models["terminal_only"]
            # Independent reference via transition residual score.
            residual = raw[:, 1:].flatten(2) - raw[:, :-1].flatten(2) @ mat.T
            direct = (
                (residual[:, :-1] @ d).sum(1) + residual[:, -1, :14] @ d[:14]
            ) / chain.sigma**2
            max_score_error = max(
                max_score_error, (direct - term_score[:, 0]).abs().max().item()
            )
            rows_for_trial = {
                key: (score, torch.ones(N, 1, dtype=dt), info, None, key)
                for key, (info, score, _, _, _) in models.items()
            }
            for target, mkey in [
                ("partial", "partial_oracle"),
                ("final", "final_oracle"),
            ]:
                marginal_info, marginal_score, _, idx, _ = models[mkey]
                # Conditional score Gaussian residual is independent of observed coordinates.
                innovation_var = max(0.0, i_term - marginal_info)
                cs = marginal_score + math.sqrt(innovation_var) * torch.randn(
                    N, 3, generator=g, dtype=dt
                )
                iid = torch.cat((term_score, cs), 1)
                rows_for_trial["iid_" + target] = (
                    iid,
                    torch.full_like(iid, 0.25),
                    i_term,
                    None,
                    mkey,
                )
                sub = cov[idx][:, idx]
                regression = torch.linalg.solve(sub, cov[idx][:, term_ix]).T
                cond_cov = cov[term_ix][:, term_ix] - regression @ cov[idx][:, term_ix]
                shift = drift[term_ix] - regression @ drift[idx]
                conditional_coef = torch.linalg.pinv(cond_cov, hermitian=True) @ shift
                cond_info = float(shift @ conditional_coef)
                max_kl_error = max(
                    max_kl_error, abs(i_term - marginal_info - cond_info)
                )
                # Validate conditional variance formula on independent draws at fixed observations.
                eps = torch.randn(40000, generator=g, dtype=dt) * math.sqrt(
                    max(cond_info, 0.0)
                )
                delta = 0.2 / math.sqrt(models["full_joint"][0])
                rel_ratio = (delta * eps - 0.5 * delta**2 * cond_info).exp()
                if cond_info > 1e-9:
                    expected = math.expm1(delta**2 * cond_info)
                    max_variance_identity_error = max(
                        max_variance_identity_error,
                        abs(rel_ratio.var().item() / expected - 1),
                    )
                xi = coordinates(chain, old, obs[:1], raw[:1], target)
                J = torch.func.jacrev(
                    lambda x: physical(
                        chain, old, obs[:1], raw[:1], x.reshape_as(xi), target
                    )[1][0]
                )(xi.flatten())
                if target == "partial":
                    for kernel in INITIAL:
                        s, weights, diag = candidates(
                            chain,
                            old,
                            obs,
                            raw,
                            kernel,
                            torch.Generator().manual_seed(19477),
                            J if kernel.guide else None,
                        )
                        score = s.flatten(2)[:, :, term_ix] @ term_coef
                        rows_for_trial[kernel.name] = (
                            score,
                            weights,
                            i_term,
                            diag,
                            mkey,
                        )
                        if kernel.name == "guide_full":
                            max_guide_error = max(
                                max_guide_error, 1 - diag["acceptance_probability"]
                            )
                else:
                    # Correctness probe only; D's full learning and nonlinear
                    # experiment require the pre-registered headroom gate.
                    for kernel in BRIDGES:
                        s, weights, diag = candidates(
                            chain,
                            old,
                            obs[:128],
                            raw[:128],
                            kernel,
                            torch.Generator().manual_seed(19477),
                            J if kernel.guide else None,
                        )
                        error = (
                            (s[:, :, -1, :14] - raw[:128, None, -1, :14])
                            .abs()
                            .max()
                            .item()
                        )
                        assert error == 0
                        if kernel.guide:
                            max_guide_error = max(
                                max_guide_error, 1 - diag["acceptance_probability"]
                            )
                        final_checks.append(
                            dict(
                                c=c,
                                direction=name,
                                kernel=kernel.name,
                                final_prefix_error=error,
                                **diag,
                            )
                        )
                    m1 = replace(BRIDGES[0], M=1)
                    assert torch.equal(
                        candidates(chain, old, obs[:1], raw[:1], m1, g)[0][:, 0],
                        raw[:1],
                    )
                    # K=H keeps bridge innovations and does not skip.
                    s, _, diag = candidates(
                        Chain(K=4), old, obs[:8], raw[:8], BRIDGES[0], g
                    )
                    assert s.shape[1] == 4 and diag["proposal_count"] == 24
                # Score identity tested conditional on the entire target vector
                # by substituting Gaussian conditional mean, including covariance.
                conditional = (raw_flat[:, idx] @ regression.T) @ term_coef
                max_conditional_error = max(
                    max_conditional_error,
                    (conditional - marginal_score[:, 0]).abs().max().item(),
                )
            for kl in [0.0, *C["joint_kl_levels"]]:
                delta = math.sqrt(2 * kl / models["full_joint"][0])
                for key, (
                    scores,
                    weights,
                    info,
                    diag,
                    target,
                ) in rows_for_trial.items():
                    val, grad, clip, ratio = metrics(
                        scores, info, weights, reward, delta
                    )
                    oi, os, _, _, _ = models[
                        target
                        if diag is not None or key.startswith("iid")
                        else "final_oracle"
                    ]
                    ov, og, _, orr = metrics(os, oi, torch.ones_like(os), reward, delta)
                    summary.append(
                        dict(
                            coupling=c,
                            direction=name,
                            method=key,
                            target=(
                                target
                                if diag is not None or key.startswith("iid")
                                else "final_oracle"
                            ),
                            joint_kl=kl,
                            theta_delta=delta,
                            outer_draws=N,
                            gradient=grad.mean().item(),
                            gradient_variance=grad.var().item(),
                            gradient_gap=(grad - og).mean().item(),
                            gradient_gap_se=(grad - og).std().item() / math.sqrt(N),
                            value=val.mean().item(),
                            value_gap=(val - ov).mean().item(),
                            value_gap_se=(val - ov).std().item() / math.sqrt(N),
                            clip_fraction=clip,
                            mean_ratio_gap=(ratio - orr).mean().item(),
                            mean_ratio_gap_se=(ratio - orr).std().item() / math.sqrt(N),
                            **(diag or {}),
                        )
                    )
    assert (
        max_score_error < 1e-8 and max_conditional_error < 1e-8 and max_kl_error < 1e-7
    )
    assert max_variance_identity_error < 0.05 and max_guide_error < 1e-9
    write_csv(output / "oracle_headroom.csv", headroom)
    write_csv(output / "linear_components.csv", summary)
    json_write(
        output / "linear_correctness.json",
        dict(
            status="PASS",
            max_score_error=max_score_error,
            max_conditional_score_error=max_conditional_error,
            max_KL_partition_error=max_kl_error,
            max_conditional_variance_relative_MC_error=max_variance_identity_error,
            max_full_guide_acceptance_deficit=max_guide_error,
            D_qualifying_settings=D_gate,
            D_triggered=D_gate >= 2,
            bridge_probes=final_checks,
            seconds=time.perf_counter() - start,
            peak_rss_mb=rss_mb(),
        ),
    )
    print("Linear double oracle complete", D_gate, flush=True)
