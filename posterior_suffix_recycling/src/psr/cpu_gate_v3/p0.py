"""Analytic and Monte Carlo population checks in float64."""

import math
import torch

from .common import csv_save, rng, write
from .objectives import ppo_gate

DT = torch.float64


def average_error(x):
    return float(x.mean()), float(x.std(unbiased=True) / math.sqrt(x.numel()))


def stationary(n, rho, generator):
    noise = torch.randn(n, 8, generator=generator, dtype=DT)
    for j in range(1, noise.shape[-1]):
        noise[:, j] = rho * noise[:, j - 1] + math.sqrt(1 - rho * rho) * noise[:, j]
    return noise


def gaussian():
    n = 131072
    gen = rng(334951)
    y = torch.randn(n, 2, dtype=DT, generator=gen)
    move = torch.tensor([0.35, 0.25], dtype=DT)
    y_shift = y @ move - move.square().sum() / 2
    execution_kl = float(move.square().sum() / 2)
    rows = []
    for c in [0, 1, 3]:
        full = execution_kl + (c * float(move[0])) ** 2 / 2
        for rho in [0.0, 0.9]:
            z = stationary(n, rho, gen)
            previous = nearly = None
            for m in [1, 2, 4, 8]:
                factor = (m + 2 * sum((m - k) * rho**k for k in range(1, m))) / m**2
                first = 1 + c * c * factor
                score = y + torch.stack(
                    (c * z[:, :m].mean(1), torch.zeros(len(y), dtype=DT)), 1
                )
                fisher = score.square().mean(0)
                fish_se = score.square().std(0) / math.sqrt(n)
                assert torch.all(
                    (fisher - torch.tensor([first, 1])).abs() < 6 * fish_se
                )
                ratio = (
                    y_shift[:, None] + (c * move[0]) * z[:, :m] - (c * move[0]) ** 2 / 2
                )
                negative_log = -torch.logsumexp(ratio, 1) + math.log(m)
                bound, se = average_error(negative_log)
                lo, hi = bound - execution_kl, full - bound
                assert min(lo, hi) >= -6 * se - 1e-11
                if previous is not None:
                    diff, diff_se = average_error(previous - negative_log)
                    if rho == 0.0:
                        assert diff >= -6 * diff_se - 1e-11
                else:
                    diff = diff_se = None
                previous = negative_log
                d = torch.tensor([1 / first, 1.0], dtype=DT)
                d *= math.sqrt(0.02) / d.norm()
                reward_gain = float(2 * d.sum() - d.square().sum())
                optimum = 2 * math.sqrt(0.04) - 0.02
                rows.append(
                    dict(
                        c=c,
                        rho=rho,
                        M=m,
                        n=n,
                        kl_y=execution_kl,
                        kl_x=full,
                        bound=bound,
                        bound_se=se,
                        F11=first,
                        F22=1,
                        F11_mc=float(fisher[0]),
                        F11_mc_se=float(fish_se[0]),
                        F22_mc=float(fisher[1]),
                        F22_mc_se=float(fish_se[1]),
                        prior_minus_bound=diff,
                        prior_minus_bound_se=diff_se,
                        matched_execution_kl=0.01,
                        theta1=float(d[0]),
                        theta2=float(d[1]),
                        exact_reward_gain=reward_gain,
                        ideal_direction_gain=optimum,
                    )
                )
                if c == 0:
                    error = (negative_log + y_shift).abs().max()
                    assert error < 2e-15
                    nearly = float(error)
                    rows[-1]["zero_nuisance_numerical_error"] = nearly
    return rows


def lower_bound():
    n = 131072
    gen = rng(44076)
    rows = []
    for rho in (0.0, 0.9):
        z = stationary(n, rho, gen)
        for kappa in (0.02, 0.1, 1.0, 4.0, 16.0, 64.0):
            log_r = (2 * kappa) ** 0.5 * z - kappa
            for m in (1, 2, 4, 8):
                statistic = -torch.logsumexp(log_r[:, :m], 1) + math.log(m)
                bound, se = average_error(statistic)
                lower = max(0.0, math.sqrt(kappa) - math.sqrt(math.log(m))) ** 2
                assert bound + 6 * se >= lower - 1e-12
                rows.append(
                    dict(
                        kappa=kappa,
                        M=m,
                        rho=rho,
                        n=n,
                        B_M=bound,
                        mc_se=se,
                        population_lower_bound=lower,
                    )
                )
    return rows


def clipping():
    n = 400000
    y, z = torch.randn(2, n, generator=rng(51731), dtype=DT)
    a = -(y - 1).square() + 2
    shift, coupling = 0.1, 5.0
    ym = (shift * y - shift * shift / 2).exp()
    joint = ym * (coupling * shift * z - (coupling * shift) ** 2 / 2).exp()
    s_y = y - shift
    s_x = s_y + coupling * (z - coupling * shift)
    gate_y, gate_x = ppo_gate(ym, a), ppo_gate(joint, a)
    values = {
        "exact_Y": a * gate_y * ym * s_y,
        "oracle_Y_gate_joint_gradient": a * gate_y * joint * s_x,
        "ordinary_joint_gate": a * gate_x * joint * s_x,
        "unclipped_joint": a * joint * s_x,
    }
    lines = []
    ref = values["exact_Y"]
    for method, g in values.items():
        center, se = average_error(g)
        gap, gap_se = average_error(g - ref)
        lines.append(
            dict(
                method=method,
                n=n,
                mean=center,
                mc_se=se,
                variance=float(g.var()),
                mean_gap=gap,
                gap_se=gap_se,
                gate_disagreement=float((gate_y != gate_x).double().mean()),
            )
        )
    oracle = lines[1]
    assert abs(oracle["mean_gap"]) < 6 * oracle["gap_se"]
    assert oracle["variance"] > lines[2]["variance"]
    return lines


def record_reward(state, key):
    k, a1, a2 = key
    return (1.0 if a1 == state else -0.5) + (0.4 if k == 2 and a2 == state else 0.0)


def selection(masses=None):
    """Finite enumeration, with prefix-causal, fixed and tail-dependent executors."""
    rows = []
    for state in (0, 1):
        old, new = 0.5, 0.75
        for executor in (
            "fixed_K1",
            "fixed_K2",
            "fixed_alternation",
            "random_matched",
            "fixed_schedule_matched_new",
            "random_matched_new",
            "prefix_causal",
            "tail_dependent",
        ):
            atoms = []
            for a1 in (0, 1):
                for a2 in (0, 1):
                    if executor in ("fixed_alternation", "random_matched"):
                        lengths = [(1, 0.5), (2, 0.5)]
                    elif executor in (
                        "fixed_schedule_matched_new",
                        "random_matched_new",
                    ):
                        lengths = [(1, 0.75), (2, 0.25)]
                    else:
                        k = {
                            "fixed_K1": 1,
                            "fixed_K2": 2,
                            "prefix_causal": 1 if a1 else 2,
                            "tail_dependent": 1 if a2 else 2,
                        }[executor]
                        lengths = [(k, 1.0)]
                    for k, p in lengths:
                        record = (k, a1, a2 if k == 2 else None)
                        atoms.append(
                            (
                                record,
                                p * 0.5 * (old if a2 else 1 - old),
                                p * 0.5 * (new if a2 else 1 - new),
                            )
                        )
            records = {}
            for key, po, pn in atoms:
                mass = records.setdefault(key, [0.0, 0.0])
                mass[0] += po
                mass[1] += pn
            assert (
                sum(m[0] for m in records.values())
                == sum(m[1] for m in records.values())
                == 1.0
            )
            exact_expected = sum(
                m[1] * record_reward(state, k) for k, m in records.items()
            )
            if masses is not None:
                for (length, a1, a2), (q0, q1) in records.items():
                    prefix_old = 0.5 if length == 1 else 0.5 * (old if a2 else 1 - old)
                    prefix_new = 0.5 if length == 1 else 0.5 * (new if a2 else 1 - new)
                    masses.append(
                        dict(
                            state=state,
                            executor=executor,
                            K=length,
                            A1=a1,
                            A2=a2,
                            p_old=prefix_old,
                            p_new=prefix_new,
                            c_old=q0 / prefix_old,
                            c_new=q1 / prefix_new,
                            q_old=q0,
                            q_new=q1,
                        )
                    )
            for form in (
                "full_augmented_joint",
                "naive_prefix",
                "exact_execution_record",
            ):
                mean_r = expected = mean_k = new_mean_k = 0.0
                for key, po, pn in atoms:
                    k, a1, a2 = key
                    if form == "full_augmented_joint":
                        ratio = pn / po
                    elif form == "exact_execution_record":
                        a, b = records[key]
                        ratio = b / a
                    else:
                        ratio = (
                            1.0
                            if k == 1
                            else (new / old if a2 else (1 - new) / (1 - old))
                        )
                    expected += po * ratio * record_reward(state, key)
                    mean_r += po * ratio
                    mean_k += po * k
                    new_mean_k += pn * k
                rows.append(
                    dict(
                        state=state,
                        executor=executor,
                        update=form,
                        old_mean_K=mean_k,
                        new_mean_K=new_mean_k,
                        mean_ratio=mean_r,
                        importance_return=expected,
                        true_new_return=exact_expected,
                        return_bias=expected - exact_expected,
                    )
                )
    for row in rows:
        target = (
            0.75
            if row["executor"] == "tail_dependent" and row["update"] == "naive_prefix"
            else 1.0
        )
        assert row["mean_ratio"] == target
        if row["update"] != "naive_prefix":
            assert abs(row["return_bias"]) < 1e-14
    return rows


def execute():
    masses = []
    rows = {
        "gaussian_fisher": gaussian(),
        "nuisance_lower_bound": lower_bound(),
        "oracle_clipping": clipping(),
        "execution_selection": selection(masses),
        "execution_record_probabilities": masses,
    }
    for name, value in rows.items():
        csv_save(f"{name}.csv", value)
    write(
        "p0_correctness.json",
        dict(
            status="PASS",
            tables={k: len(v) for k, v in rows.items()},
            precision="float64",
            mc_unit="independent outer draws",
        ),
    )
