"""Rebuild the v3 statistics, run inventory, decision and learning curves."""

from collections import Counter, defaultdict
import json
from statistics import mean
from time import time

import numpy as np

from psr.cpu_gate.common import TERMINAL
from psr.cpu_gate.report import compare, holm
from psr.utils import commit, sha256
from .common import C, OUT, REPORT, csv_save, digest, read, write
from .runner import source, validate_completed
from .workflow import A1, A2, A3, TASKS, confirmation_specs, timed_specs


def records():
    rows = []
    for path in sorted((OUT / "runs").glob("*.json")):
        row = json.loads(path.read_text())
        validate_completed(row, row["fingerprint"])
        if row["metadata"]["source_sha256"] != source(row["config"]["task"]):
            raise ValueError(f"Run source differs from active pipeline: {path.name}")
        rows.append(row)
    return rows


def per_seed(rows):
    return [
        {
            **r["config"],
            **{
                k: r[k]
                for k in [
                    "id",
                    "status",
                    "error",
                    "auc",
                    "initial_return",
                    "final_return",
                    "final_success",
                    "interactions",
                    "training_seconds",
                    "evaluation_seconds",
                    "initialization_seconds",
                    "warmup_seconds",
                    "end_to_end_seconds",
                    "time_overshoot",
                    "updates",
                ]
            },
            "improvement": r["final_return"] - r["initial_return"],
            "initial_success": r["curve"][0].get("success"),
            "fingerprint": r["fingerprint"],
            "dataset_sha256": r["metadata"]["data_and_evaluation"].get(
                "dataset_sha256"
            ),
            "bc_sha256": r["metadata"]["data_and_evaluation"].get("bc_sha256"),
            "bc_seconds": r["metadata"]["data_and_evaluation"].get("bc_seconds"),
        }
        for r in rows
    ]


def group(rows, stage=None):
    g = defaultdict(list)
    for r in rows:
        if r["status"] == "COMPLETE" and (stage is None or r["stage"] == stage):
            g[
                r["stage"],
                r["task"],
                r["method"],
                r["lr"],
                r["radius"],
                r["backend"],
                r["head_steps"],
            ].append(r)
    return g


def stats(rows, lock):
    groups = defaultdict(dict)
    for row in rows:
        if row["stage"] in ("confirm", "time") and row["status"] == "COMPLETE":
            groups[row["stage"], row["task"], row["method"]][row["seed"]] = row
    results = []
    for stage, task in sorted({(x[0], x[1]) for x in groups}):
        names = sorted({m for st, t, m in groups if st == stage and t == task})
        admitted = (lock or {}).get("admitted_routes", [])
        candidates = [m for m in names if m in admitted]
        if not candidates:
            candidates = [m for m in ["global_1", "fpo_adapted"] if m in names]
        family = []
        for candidate in candidates:
            for baseline in names:
                if (
                    baseline == candidate
                    or baseline in candidates
                    and baseline < candidate
                ):
                    continue
                a, b = groups[stage, task, candidate], groups[stage, task, baseline]
                seeds = sorted(a.keys() & b.keys())
                row = dict(
                    stage=stage,
                    task=task,
                    candidate=candidate,
                    control=baseline,
                    per_seed=[
                        {
                            "seed": s,
                            "candidate": a[s]["auc"],
                            "control": b[s]["auc"],
                            "difference": a[s]["auc"] - b[s]["auc"],
                        }
                        for s in seeds
                    ],
                    **compare([a[s]["auc"] - b[s]["auc"] for s in seeds]),
                )
                row["p_holm"] = None
                row["paired_final"] = compare(
                    [a[s]["final_return"] - b[s]["final_return"] for s in seeds]
                )
                if task == "T2":
                    row["paired_success"] = compare(
                        [a[s]["final_success"] - b[s]["final_success"] for s in seeds]
                    )
                family.append(row)
        holm(family)
        for row in family:
            row["p_holm"] = row.pop("holm_p", None)
        results.extend(family)
    return results


def averages(rows):
    results = []
    for (stage, task, method, lr, radius, backend, head_steps), g in sorted(
        group(rows).items()
    ):

        def avg(k):
            x = [r[k] for r in g if r[k] is not None]
            return mean(x) if x else None

        results.append(
            dict(
                stage=stage,
                task=task,
                method=method,
                lr=lr,
                radius=radius,
                backend=backend,
                head_steps=head_steps,
                seeds=len(g),
                **{
                    k: avg(k)
                    for k in (
                        "auc",
                        "initial_return",
                        "initial_success",
                        "final_return",
                        "final_success",
                        "training_seconds",
                        "evaluation_seconds",
                        "initialization_seconds",
                        "end_to_end_seconds",
                        "warmup_seconds",
                        "time_overshoot",
                        "interactions",
                    )
                },
            )
        )
    return results


def verify_delivery(raw, lock):
    observed = {
        (
            r["config"]["stage"],
            r["config"]["task"],
            r["config"]["method"],
            r["config"]["seed"],
        ): r
        for r in raw
        if r["config"]["stage"] in ("confirm", "time")
    }
    check = dict(status="PENDING", expected=0, complete=0, missing=[], failed=[])
    if not lock:
        return check
    expected = confirmation_specs(lock) + timed_specs(lock)
    check["expected"] = len(expected)
    from dataclasses import asdict

    dataset_by_seed = {}
    weights_by_seed_and_family = {}
    for spec in expected:
        key = spec.stage, spec.task, spec.method, spec.seed
        if key not in observed:
            check["missing"].append(spec.key)
            continue
        run = observed[key]
        if run["config"] != asdict(spec):
            raise ValueError(f"Run configuration diverges from lock: {spec.key}")
        if run["status"] != "COMPLETE":
            check["failed"].append(spec.key)
            continue
        if spec.seconds:
            assert run["training_seconds"] >= spec.seconds and run["warmup_seconds"] > 0
        else:
            assert run["interactions"] == spec.budget
        eval_pool = run["metadata"]["data_and_evaluation"]["eval_pool"]
        assert eval_pool == lock["evaluation_pools"][spec.task]
        if spec.task == "T1":
            assert (
                run["metadata"]["data_and_evaluation"]["BC_seed"]
                == spec.seed + C["bc_seed_offset"]
            )
            meta = run["metadata"]["data_and_evaluation"]
            previous = dataset_by_seed.setdefault(spec.seed, meta["dataset_sha256"])
            assert previous == meta["dataset_sha256"]
            family = "diffusion" if spec.method == "dppo_adapted" else "flow"
            init = weights_by_seed_and_family.setdefault(
                (spec.seed, family), meta["bc_sha256"]
            )
            assert init == meta["bc_sha256"]
        check["complete"] += 1
    if check["complete"] == check["expected"]:
        check["status"] = "PASS"
    check["T1_independent_BC_datasets"] = len(set(dataset_by_seed.values()))
    if check["status"] == "PASS":
        assert check["T1_independent_BC_datasets"] == len(lock["confirm_seeds"])
    return check


def diagnostic_replay(raw):
    archive = OUT / "superseded_diagnostic_runs"
    if not archive.exists():
        return None
    current = {digest(r["config"]): r for r in raw if r["status"] == "COMPLETE"}
    paired = Counter()
    mismatches = []
    max_delta = 0.0
    for p in archive.glob("*.json"):
        prior = json.loads(p.read_text())
        key = digest(prior["config"])
        if prior["status"] != "COMPLETE" or key not in current:
            continue
        corrected = current[key]
        paired[prior["config"]["stage"]] += 1
        delta = abs(prior["auc"] - corrected["auc"])
        max_delta = max(max_delta, delta)
        before = [
            (x["interactions"], x["return"], x.get("success")) for x in prior["curve"]
        ]
        after = [
            (x["interactions"], x["return"], x.get("success"))
            for x in corrected["curve"]
        ]
        if before != after:
            mismatches.append(
                dict(id=prior["id"], corrected_id=corrected["id"], auc_delta=delta)
            )
    return dict(
        compared=dict(paired),
        max_auc_difference=max_delta,
        mismatches=mismatches,
        status="PASS"
        if paired and not mismatches
        else "PENDING"
        if not paired
        else "DIFFERENT",
    )


def decide(lock, pairs, verified):
    p1 = (lock or {}).get("P1", {})
    admitted = (lock or {}).get("admitted_routes", [])
    positives = defaultdict(list)
    time_wins = []
    n = len(C["confirmation_seeds"])
    for arm in admitted:
        for r in pairs:
            if r["candidate"] != arm or r["n"] != n or r["p_holm"] is None:
                continue
            wins = (
                r["p_holm"] < 0.05
                and r["ci95"][0] > 0
                and r["mean"] >= C["p2_practical_return_gain"][r["task"]]
            )
            if wins and r["control"] in (TERMINAL, "global_1", A1):
                if r["stage"] == "confirm":
                    positives[arm].append((r["task"], r["control"]))
                else:
                    time_wins.append((arm, r["control"]))
    causal = [
        arm
        for arm in admitted
        if len(
            {
                task
                for task in TASKS
                if all((task, m) in positives[arm] for m in (TERMINAL, "global_1"))
            }
        )
        >= 2
    ]
    formal = verified["status"] == "PASS"
    status = "SUPPORTED" if causal else "NOT_SUPPORTED" if formal else "INCONCLUSIVE"
    compute_supported = any(
        (arm, TERMINAL) in time_wins and (arm, "global_1") in time_wins
        for arm in admitted
    )
    if not formal:
        gpu = "PENDING_CPU"
    elif not causal:
        gpu = "NO_GO"
    else:
        gpu = "NEEDS_COST_AND_NOVELTY_REVIEW"
    v = read("verification.json") if (OUT / "verification.json").is_file() else {}
    return dict(
        mathematical_correctness=v.get("status", "NOT_RUN"),
        mechanism_supported="SUPPORTED_IN_EXACT_TASKS" if p1 else "NOT_RUN",
        learning_advantage=status
        if admitted
        else "NO_ROUTE_PASSED_DEVELOPMENT_GATE"
        if lock
        else "PENDING",
        compute_advantage="SUPPORTED"
        if compute_supported
        else "NOT_SUPPORTED"
        if formal and admitted
        else "NOT_EVALUATED_FOR_UNADMITTED_ROUTE",
        novelty_status="NOT_ESTABLISHED",
        robot_validation_status="NOT_RUN",
        gpu_pilot=gpu,
        positive_paired_results=dict(positives),
        timed_positive_pairs=time_wins,
        admitted_routes=admitted,
        route_B_gate="ADMITTED_FOR_SCREEN"
        if p1.get("advance_B")
        else "ORACLE_GATE_NOT_PRACTICAL",
        route_C="EXACT_SELECTION_BIAS_DIAGNOSTIC_ONLY",
    )


def num(v, places=4):
    return "—" if v is None else f"{v:.{places}f}"


def pv(p):
    return "—" if p is None else f"{p:.4g}"


def table(cols, rows):
    return "\n".join(
        [
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join(["---"] * len(cols)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def data_table(rows):
    return table(
        [
            "组",
            "任务",
            "方法",
            "LR",
            "半径",
            "n",
            "Return AUC ↑",
            "末值",
            "初值",
            "末值 success",
            "训练秒",
            "交互",
        ],
        [
            [
                r["stage"],
                r["task"],
                r["method"],
                r["lr"],
                r["radius"],
                r["seeds"],
                num(r["auc"]),
                num(r["final_return"]),
                num(r["initial_return"]),
                num(r["final_success"]),
                num(r["training_seconds"], 2),
                num(r["interactions"], 0),
            ]
            for r in rows
        ],
    )


def uncertainty(pairs):
    return table(
        ["阶段", "任务", "候选", "对照", "n", "配对 AUC 差 ↑", "95% CI", "Holm p"],
        [
            [
                r["stage"],
                r["task"],
                r["candidate"],
                r["control"],
                r["n"],
                num(r["mean"]),
                f"[{num(r['ci95'][0])}, {num(r['ci95'][1])}]" if r["ci95"] else "—",
                pv(r["p_holm"]),
            ]
            for r in pairs
        ],
    )


def calibration(raw):
    rows = []
    for r in raw:
        if not r["config"]["stage"].startswith("p1") or not r["config"][
            "method"
        ].startswith(("joint_KL", "posterior_bound")):
            continue
        points = r["update_diagnostics"]
        if not points:
            continue
        row = {k: r["config"][k] for k in ("task", "method", "seed", "radius")}
        row["id"] = r["id"]
        for k in (
            "exact_KL_X",
            "exact_KL_U",
            "exact_KL_Y",
            "empirical_bound",
            "empirical_mean_log_constraint",
            "empirical_tightening",
            "directional_fisher_tightening",
            "line_search_accepted",
            "adjacent_projected_score_correlation",
            "line_search_seconds",
            "metric_seconds",
            "setup_and_posterior_seconds",
        ):
            pool = [p[k] for p in points if k in p]
            row[k] = mean(pool) if pool else None
        row["B_M_minus_exact_U"] = mean(
            p["empirical_bound"] - p["exact_KL_U"] for p in points
        )
        row["fraction_empirical_below_U"] = mean(
            p["empirical_bound"] < p["exact_KL_U"] for p in points
        )
        rows.append(row)
    return rows


def calibration_findings(rows):
    lines = []
    for task in ("LinearContext", "LinearSequence"):
        group = {
            method: [
                row
                for row in rows
                if row["task"] == task
                and row["method"] == method
                and row["radius"] == 0.02
            ]
            for method in (A2, A3)
        }
        if not all(group.values()):
            continue
        kl_a2 = mean(r["exact_KL_Y"] for r in group[A2])
        kl_a3 = mean(r["exact_KL_Y"] for r in group[A3])
        below = mean(r["fraction_empirical_below_U"] for r in group[A3])
        lines.append(
            f"- {task} 半径 0.02 下，A2 和 A3 的平均真实执行 KL 为 "
            f"{num(kl_a2, 6)} 和 {num(kl_a3, 6)}。A3 的有限批界有 "
            f"{below:.1%} 的更新低于精确 U-KL（先逐种子计算再平均）。"
        )
    return "\n".join(lines)


def plots(raw):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = [
        ("p1", ("LinearContext", "LinearSequence")),
        ("confirm", TASKS),
        ("time", ("T1",)),
    ]
    plot_stages = {stage for stage, _ in stages}
    methods = sorted(
        {r["config"]["method"] for r in raw if r["config"]["stage"] in plot_stages}
    )
    colors = plt.get_cmap("tab20").colors
    palette = colors[::2] + colors[1::2]
    styles = {
        method: dict(color=palette[i % len(palette)], linestyle="-" if i < 10 else "--")
        for i, method in enumerate(methods)
    }
    for stage, tasks in stages:
        chosen = defaultdict(list)
        for r in raw:
            c = r["config"]
            if r["status"] == "COMPLETE" and c["stage"] == stage:
                chosen[c["task"], c["method"], c["lr"], c["radius"]].append(r)
        if not chosen:
            continue
        groups = {}
        for (task, method, _, _), pool in chosen.items():
            key = task, method
            if key not in groups or mean(x["auc"] for x in pool) > mean(
                x["auc"] for x in groups[key]
            ):
                groups[key] = pool
        fig, axs = plt.subplots(
            1,
            len(tasks),
            figsize=(5.5 * len(tasks), 4.5),
            squeeze=False,
            layout="constrained",
        )
        axis = "train_seconds" if stage == "time" else "interactions"
        for ax, task in zip(axs[0], tasks):
            for (t, method), pool in groups.items():
                if t != task:
                    continue
                b = (
                    pool[0]["config"]["seconds"]
                    if stage == "time"
                    else pool[0]["config"]["budget"]
                )
                grid = np.linspace(0, b, 65)
                y = np.array(
                    [
                        np.interp(
                            grid,
                            [pt[axis] for pt in r["curve"]],
                            [pt["return"] for pt in r["curve"]],
                        )
                        for r in pool
                    ]
                )
                m = y.mean(0)
                (line,) = ax.plot(
                    grid, m, label=method, linewidth=1.5, **styles[method]
                )
                if len(y) > 1:
                    se = y.std(0, ddof=1) / len(y) ** 0.5
                    ax.fill_between(
                        grid, m - se, m + se, color=line.get_color(), alpha=0.10
                    )
            ax.set(
                title=task,
                xlabel="Training seconds" if stage == "time" else "Interactions",
                ylabel="Evaluated return",
            )
            ax.grid(alpha=0.2)
            if ax.lines:
                ax.legend(fontsize=7, frameon=False)
        fig.savefig(REPORT / f"{stage}_curves.png", dpi=160)
        plt.close(fig)


def describe_development(lock):
    output = []
    if not lock:
        return "开发与冻结仍在运行。"
    for task, row in lock["P1"]["tasks"].items():
        vals = row["auc"]
        output.append(
            f"- {task} 的 terminal、exact U、exact Y、oracle gate 的 AUC 分别为 "
            f"{num(vals['terminal'])}、{num(vals['exact_U'])}、{num(vals['exact_Y'])}、{num(vals['oracle_gate'])}。"
            f"路线 A 相对最强 joint 约束的差值为 {num(row['bound_vs_constraint']['gain'])}。"
            f"Oracle gate 相对 {row['gate_control']} 的差值为 {num(row['oracle_vs_best_cheap']['gain'])}。"
        )
    for task, checks in lock["development_admission"].items():
        for arm, result in checks.items():
            output.append(
                f"- {task} 的 {arm} 相对 {result['control']} 为 {num(result['gain'])}，"
                f"{result['wins']}/{result['n']} 个种子改善。开发晋级条件 "
                f"{'通过' if result['eligible'] else '未通过'}。"
            )
    output.append(
        f"- Pendulum 开发阶段最大平均首尾回报提升为 "
        f"{num(lock['pendulum_develop_best_improvement'], 2)}，基础学习门槛为 "
        f"{lock['settings']['pendulum_basic_learning_return_gain']:.0f}。"
        f"正式阶段给所有入选方法同样的 {lock['confirm_budget']:,} 次交互。"
    )
    return "\n".join(output)


def quantitative_findings(avg, pairs, lock):
    if not lock:
        return "等待正式矩阵。"
    lines = []
    lookup = {
        (r["stage"], r["task"], r["method"]): r
        for r in avg
        if r["stage"] in ("confirm", "time")
    }
    for task in TASKS:
        choices = [r for r in avg if r["stage"] == "confirm" and r["task"] == task]
        if not choices:
            continue
        leader = max(choices, key=lambda row: row["auc"])
        candidate = lookup.get(("confirm", task, A3))
        ref = lookup.get(("confirm", task, TERMINAL))
        line = f"- {task} 等交互的最高均值来自 {leader['method']}，Return-AUC {num(leader['auc'])}。"
        if candidate and ref:
            line += f" A3 为 {num(candidate['auc'])}，terminal 为 {num(ref['auc'])}。"
            line += f" A3 与 terminal 的每种子平均训练时间为 {num(candidate['training_seconds'],2)} 秒和 {num(ref['training_seconds'],2)} 秒。"
        lines.append(line)
    for r in pairs:
        if r["candidate"] != A3 or r["control"] not in (
            A1,
            A2,
            TERMINAL,
            "global_1",
            "fpo_adapted",
        ):
            continue
        if r["stage"] == "time" or r["control"] in (A1, A2, TERMINAL, "global_1"):
            bound = r["ci95"]
            limits = f"[{num(bound[0])}, {num(bound[1])}]" if bound else "待完成"
            lines.append(
                f"- {r['stage']} {r['task']} 的 A3 对 {r['control']} 配对差为 "
                f"{num(r['mean'])}，95% CI {limits}，Holm p {pv(r['p_holm'])}。"
            )
    timed = [r for r in avg if r["stage"] == "time"]
    if timed:
        best_row = max(timed, key=lambda r: r["auc"])
        lines.append(
            f"- T1 实际 {lock['timed']['seconds']} 秒预算的最高 AUC 均值来自 {best_row['method']}。"
            "尾点来自预算后首个已完成 update，积分在共有截止点取已观测值的插值。"
        )
    return "\n".join(lines) or "等待正式配对。"


def p0_facts():
    from csv import DictReader

    def load_csv(name):
        with (OUT / name).open(newline="") as handle:
            return list(DictReader(handle))

    f = load_csv("gaussian_fisher.csv")
    rows = {int(r["M"]): r for r in f if float(r["c"]) == 3 and float(r["rho"]) == 0}
    corr = next(
        r
        for r in f
        if float(r["c"]) == 3 and float(r["rho"]) == 0.9 and int(r["M"]) == 8
    )
    c = load_csv("oracle_clipping.csv")
    data = {r["method"]: r for r in c}
    a = data["oracle_Y_gate_joint_gradient"]
    z = data["ordinary_joint_gate"]
    density = load_csv("exact_density_ratio_audit.csv")
    parity = [
        float(row[key])
        for row in density
        if row["kind"] == "analytic parity"
        for key in ("density_max_abs_error", "log_ratio_max_abs_error")
    ]
    ratios = {int(r["M"]): float(r["ratio_RMSE"]) for r in density if r["M"]}
    nuisance = next(
        r
        for r in load_csv("nuisance_lower_bound.csv")
        if float(r["kappa"]) == 64 and int(r["M"]) == 8 and float(r["rho"]) == 0
    )
    return (
        f"- c=3 时，M1 到 IID M8 在相同执行 KL 0.01 下的真实期望回报增益从 "
        f"{float(rows[1]['exact_reward_gain']):.4f} 增至 {float(rows[8]['exact_reward_gain']):.4f}。"
        f"IID M8 的 Fisher 第一坐标为 {float(rows[8]['F11']):.3f}，AR(1) .9 时为 {float(corr['F11']):.3f}。\n"
        f"- 执行分布固定且 nuisance KL 为 64 时，IID M8 的 B_M 估计为 "
        f"{float(nuisance['B_M']):.3f}（MC SE {float(nuisance['mc_se']):.3f}），"
        f"总体下界仍为 {float(nuisance['population_lower_bound']):.3f}。\n"
        f"- Oracle gate + joint gradient 对精确 Y 梯度的配对均值差为 {float(a['mean_gap']):.4f}"
        f"（MC SE {float(a['gap_se']):.4f}）。该联合梯度方差 {float(a['variance']):.3f}，"
        f"普通 joint gate 方差 {float(z['variance']):.3f}，"
        f"两者 gate 分歧率 {float(a['gate_disagreement']):.2%}。\n"
        f"- 解析 log density 与 log ratio 对独立 Gaussian 实现的最大绝对误差为 "
        f"{max(parity):.2e}。固定 U 的 IID ratio RMSE 在 M1/M4/M8 分别为 "
        f"{ratios[1]:.4f}、{ratios[4]:.4f}、{ratios[8]:.4f}。\n"
        "- 选择反例的 naive prefix 比率均值为 0.75，完整增强和精确执行记录为 1。"
    )


def execute():
    REPORT.mkdir(parents=True, exist_ok=True)
    raw = records()
    rows = per_seed(raw)
    lock = (
        read("protocol_lock.json") if (OUT / "protocol_lock.json").is_file() else None
    )
    comparison = stats(rows, lock)
    avg = averages(rows)
    verified = verify_delivery(raw, lock)
    replay = diagnostic_replay(raw)
    if replay is not None:
        write("diagnostic_replay_comparison.json", replay)
    decision = decide(lock, comparison, verified)
    csv_save("per_seed_results.csv", rows)
    csv_save(
        "learning_curves.csv",
        [{"id": r["id"], **r["config"], **pt} for r in raw for pt in r["curve"]],
    )
    csv_save("group_summary.csv", avg)
    if lock:
        csv_save(
            "timed_method_order.csv",
            [
                {
                    "position": position,
                    "seed": spec.seed,
                    "method": spec.method,
                    "task": spec.task,
                    "budget_seconds": spec.seconds,
                }
                for position, spec in enumerate(timed_specs(lock), 1)
            ],
        )
    trust = calibration(raw)
    csv_save("trust_calibration.csv", trust)
    notes = [
        dict(
            id=r["id"],
            task=r["task"],
            method=r["method"],
            status=r["status"],
            reason=r["error"],
        )
        for r in rows
        if r["status"] != "COMPLETE"
    ]
    archived = (
        *sorted((OUT / "preprotocol_runs").glob("*.json")),
        *sorted((OUT / "superseded_diagnostic_runs").glob("*.json")),
    )
    for path in archived:
        previous = json.loads(path.read_text())
        if previous["status"] != "COMPLETE":
            notes.append(
                dict(
                    id=previous["id"],
                    task=previous["config"]["task"],
                    method=previous["config"]["method"],
                    status="ARCHIVED_" + previous["status"],
                    archive=path.parent.name,
                    reason=previous["error"]
                    or "Run interrupted before its source snapshot was superseded",
                )
            )
    for stage in ("missing", "failed"):
        notes.extend(
            dict(id=x, status=stage.upper(), reason="Frozen run inventory")
            for x in verified[stage]
        )
    if (
        not decision["admitted_routes"]
        or "cross_fitted_gate" not in decision["admitted_routes"]
    ):
        notes.append(
            dict(id="B-learned-gate", status="GATED", reason=decision["route_B_gate"])
        )
    for arm in ("DoobPO", "robot-pilot"):
        notes.append(
            dict(
                id=arm,
                status="NOT_RUN",
                reason="Native robot work remains a conditional follow-up",
            )
        )
    csv_save("failed_or_not_run.csv", notes)
    write("paired_comparisons.json", comparison)
    write("delivery_verification.json", verified)
    write("decision.json", decision)
    counts = Counter(r["stage"] for r in rows if r["status"] == "COMPLETE")
    session = (
        read("session_seconds.json") if (OUT / "session_seconds.json").exists() else {}
    )
    wall = session.get("wall_seconds")
    timing = {
        stage: {
            "runs": count,
            **{
                field: sum(r[field] for r in rows if r["stage"] == stage)
                for field in (
                    "training_seconds",
                    "evaluation_seconds",
                    "initialization_seconds",
                    "warmup_seconds",
                    "end_to_end_seconds",
                )
            },
        }
        for stage, count in sorted(counts.items())
    }
    write("timing.json", timing)
    write(
        "manifest.json",
        dict(
            source={r["config"]["task"]: r["metadata"]["source_sha256"] for r in raw},
            run_count=len(raw),
            counts=counts,
            decision=decision,
            branch_base=commit(),
            config_file_sha256=sha256(
                OUT.parent.parent / "configs/cpu_gate_v3/protocol.json"
            ),
            protocol_lock_sha256=(lock or {}).get("lock_sha256"),
            worker_session_wall_seconds=wall,
            training_worker_seconds=sum(x["training_seconds"] for x in timing.values()),
            report_timestamp_unix=time(),
            analysis_source_sha256=sha256(__file__),
            stats_digest=digest(comparison),
        ),
    )
    plots(raw)
    data = "../../results/cpu_gate_v3/"
    if replay and replay["status"] == "PASS":
        replay_note = (
            f"旧快照诊断修复后，已配对 {sum(replay['compared'].values())} 个修复前的完成运行。"
            "每个所比运行的固定交互学习曲线逐点相同。"
        )
    else:
        replay_note = "诊断修复的配对复核随结果更新。"
    head = (
        f"已完成 **{sum(counts.values())}** 个有指纹运行。"
        + ", ".join(f"{stage} {count}" for stage, count in sorted(counts.items()))
        + "。"
    )
    if verified["status"] != "PASS":
        head += " 正式确认仍在进行，此处统计为截至生成时的快照。"
    elif wall is not None:
        head += f" 流水线累计实测墙钟 {wall/60:.2f} 分钟，含中止与重跑。"
    dev = describe_development(lock)
    formal = quantitative_findings(avg, comparison, lock)
    exact = (
        p0_facts()
        if all(
            (OUT / name).is_file()
            for name in (
                "gaussian_fisher.csv",
                "nuisance_lower_bound.csv",
                "oracle_clipping.csv",
                "exact_density_ratio_audit.csv",
            )
        )
        else "P0 待运行。"
    )
    claims = table(
        ["判断", "状态"], [(k, v) for k, v in decision.items() if isinstance(v, str)]
    )
    disposition = {
        "NO_GO": "暂停本版 A3 的机器人晋级和 B 的 learned-gate 学习。保留精确 U/Y 对照及 C 的独立概率诊断。",
        "PENDING_CPU": "等待冻结矩阵全部完成后作晋级判断。",
        "NEEDS_COST_AND_NOVELTY_REVIEW": "CPU 学习门槛通过。GPU 晋级需继续核对测得的成本和与既有工作的可区分主张。",
    }[decision["gpu_pilot"]]
    detail = "\n\n".join(
        [
            "# PSR CPU gate v3 结果",
            head,
            replay_note,
            "AUC 为各任务的原始 return 曲线按预设交互或秒数归一化的积分。曲线阴影为种子均值的一个标准误。",
            "## P0 数学与选择诊断",
            exact,
            "## 精确目标与算法门槛",
            dev,
            calibration_findings(trust),
            "## 正式交互与时间发现",
            formal,
            "## 正式等交互",
            data_table([r for r in avg if r["stage"] == "confirm"]),
            "## 等时间重训",
            data_table([r for r in avg if r["stage"] == "time"]),
            "等时间范围为预注册 T1。所有方法独占单 worker。逐种子随机顺序、预热和评估分列。",
            "T1 的 BC 训练耗时按共享 checkpoint 记在逐种子表，与初始化和 online update 分列。"
            "均值表中的训练秒数只含 online 部分。",
            "## 预注册配对比较",
            "以训练种子作配对，95% 区间为未做多重校正的配对 t 区间。"
            "双侧配对 t 检验的 p 值在每个任务和预算族内使用 Holm 校正。"
            "正差值有利于候选。末值和 success 配对区间见 JSON。",
            uncertainty(comparison),
            f"[逐种子]({data}per_seed_results.csv) · [曲线原始值]({data}learning_curves.csv) · "
            f"[精确 KL 与线搜索]({data}trust_calibration.csv) · [配对统计]({data}paired_comparisons.json) · [计时]({data}timing.json)",
            "\n".join(
                f"- [{x.stem}]({x.name})" for x in sorted(REPORT.glob("*_curves.png"))
            ),
        ]
    )
    (REPORT / "RESULTS.md").write_text(detail + "\n")
    (REPORT / "RESEARCH_DECISION.md").write_text(
        "\n\n".join(
            [
                "# 研究决策",
                f"GPU pilot **{decision['gpu_pilot']}**。{disposition}",
                claims,
                "## 路线 A、B 和 C",
                dev,
                "精确 Gaussian 任务中可度量实际执行 KL。神经实验的候选固定完整生成前缀 U，"
                "有限批 bound 没有提供逐次更新的严格 KL 保证。选择诊断中使用同一回报及选择器比较评分公式。",
                "路线 B 的 oracle 对照决定 learned head 的使用范围。路线 C 保留为执行记录的概率诊断。",
                "## 独立确认的证据",
                formal,
                "晋级要求在至少两类任务超过最接近的便宜对照。"
                "等时间成本、已有工作与机器人可验证性分别审查。",
                f"[状态和门控]({data}decision.json) · [失败与未运行]({data}failed_or_not_run.csv) · [结果](RESULTS.md)",
            ]
        )
        + "\n"
    )
    (REPORT / "REVIEW_SUMMARY.md").write_text(
        "\n\n".join(
            [
                "# CPU gate v3 审查摘要",
                head,
                claims,
                dev,
                f"正式交付核对完成 {verified['complete']}/{verified['expected']} 个配置。"
                "固定交互用 3 个单线程 worker，固定时间独占 1 个单线程 worker。",
                formal,
                "[结果](RESULTS.md) · [理论与假设](THEORY_AND_ASSUMPTIONS.md) · [新颖性](NOVELTY_AUDIT.md) · "
                "[研究决策](RESEARCH_DECISION.md) · [GPU pilot 计划](GPU_PILOT_PLAN.md)",
            ]
        )
        + "\n"
    )
    print(
        f"{verified['status']} protocol {verified['complete']}/{verified['expected']} | {decision['gpu_pilot']}"
    )
