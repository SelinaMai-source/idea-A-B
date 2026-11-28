"""Rebuild statistics and plots from CPU gate artifacts."""

import json
import math
import numpy as np
from scipy.stats import t as student_t
from .common import C, OUT, REPORT, TERMINAL, ORIGINAL, PAPERS, read, write, write_csv


def compare(diff):
    d = np.asarray(diff)
    n = len(d)
    if n < 2:
        return dict(
            n=n, mean=float(d.mean()) if n else None, ci95=None, p=None, dz=None
        )
    mu, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    radius = float(student_t.ppf(0.975, n - 1) * se)
    p = float(2 * student_t.sf(abs(mu / se), n - 1)) if se else (0.0 if mu else 1.0)
    return dict(
        n=n, mean=mu, ci95=[mu - radius, mu + radius], p=p, dz=mu / sd if sd else None
    )


def holm(rows):
    ranked = sorted((r for r in rows if r["p"] is not None), key=lambda r: r["p"])
    adjusted = 0.0
    for i, r in enumerate(ranked):
        adjusted = max(adjusted, min(1.0, (len(ranked) - i) * r["p"]))
        r["holm_p"] = adjusted


def execute():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    REPORT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(p.read_text()) for p in sorted((OUT / "runs").glob("*.json"))]
    lock = read("protocol_lock.json")
    linear = read("linear_correctness.json")
    aggregate = {}
    curves = []
    seeds = []
    for r in rows:
        slim = {
            k: v for k, v in r.items() if k not in ("config", "curve", "diagnostics")
        }
        for name in [
            "posterior_seconds",
            "guide_seconds",
            "old_density_seconds",
            "density_seconds",
            "backward_seconds",
            "optimizer_steps",
        ]:
            slim[name] = sum(d.get(name, 0.0) for d in r["diagnostics"])
        for k in ["discounted_return", "success", "goal_steps"]:
            slim[k] = r["curve"][-1].get(k)
        slim["checkpoint_load"] = (
            'torch.load(path,map_location="cpu",weights_only=False), then load actor/critic state_dict with saved config'
        )
        seeds.append(slim)
        curves.extend(
            dict(
                run_id=r["run_id"],
                task=r["task"],
                method=r["method"],
                stage=r["stage"],
                seed=r["seed"],
                lr=r["lr"],
                **x,
            )
            for x in r["curve"]
        )
        if r["status"] == "COMPLETE" and r["stage"] == "confirm":
            aggregate.setdefault((r["task"], r["method"]), {})[r["seed"]] = r
    write_csv(OUT / "learning_curves.csv", curves)
    write_csv(OUT / "per_seed_results.csv", seeds)
    pairs = []
    for task, champions in [("T1", lock["champions"]), ("T2", lock["champions"][:1])]:
        baseline_methods = (
            [TERMINAL, *PAPERS] if task == "T1" else [TERMINAL, ORIGINAL, "fpo_adapted"]
        )
        for champion in champions:
            for baseline in baseline_methods:
                a = aggregate.get((task, champion), {})
                b = aggregate.get((task, baseline), {})
                shared = sorted(set(a) & set(b))
                diffs = [
                    (b[s]["AUC"] - a[s]["AUC"]) * (1 if task == "T1" else -1)
                    for s in shared
                ]
                pairs.append(
                    dict(
                        task=task,
                        champion=champion,
                        baseline=baseline,
                        differences=dict(zip(shared, diffs)),
                        positive_favors_candidate=True,
                        **compare(diffs),
                    )
                )
        holm([r for r in pairs if r["task"] == task])
    write("paired_comparisons.json", pairs)
    missing = []
    for p in sorted((OUT / "failures").glob("*.json")):
        r = json.loads(p.read_text())
        missing.append({k: v for k, v in r.items() if k != "traceback"})
    for task, methods in lock["frozen_methods"].items():
        for method in methods:
            for seed in C["confirmation_seeds"]:
                if seed not in aggregate.get((task, method), {}):
                    missing.append(
                        dict(
                            stage="confirm",
                            task=task,
                            method=method,
                            seed=seed,
                            status="NOT_RUN_OR_INCOMPLETE",
                            reason="See checkpoint or failure log",
                        )
                    )
    if not linear["D_triggered"]:
        missing.append(
            dict(
                stage="learn",
                method="D bridge",
                status="NOT_RUN_GATE",
                reason="Double-oracle trigger not met",
            )
        )
    missing.extend(
        [
            dict(
                stage="formal_compute_matched",
                status="NOT_RUN",
                reason="Observed common time only",
            ),
            dict(stage="robot", status="NOT_TESTED", reason="CPU gate scope"),
        ]
    )
    write_csv(OUT / "failed_and_skipped_runs.csv", missing)
    time_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for i, task in enumerate(["T1", "T2"]):
        ta = [
            r
            for (t, _), group in aggregate.items()
            if t == task
            for r in group.values()
        ]
        if not ta:
            continue
        stop = min(r["train_seconds"] for r in ta)
        metric = "reward" if task == "T1" else "discounted_return"
        wall = np.linspace(0, stop, 41)
        for r in ta:
            x = [q["training_seconds"] for q in r["curve"]]
            time_rows.append(
                dict(
                    task=task,
                    method=r["method"],
                    seed=r["seed"],
                    seconds=stop,
                    metric=float(np.interp(stop, x, [q[metric] for q in r["curve"]])),
                    interactions=float(
                        np.interp(stop, x, [q["step"] for q in r["curve"]])
                    ),
                )
            )
        for (t, method), rs in sorted(aggregate.items()):
            if t != task:
                continue
            group = list(rs.values())
            x = [r["step"] for r in group[0]["curve"]]
            y = np.mean([[q[metric] for q in r["curve"]] for r in group], 0)
            axes[i, 0].plot(x, y, label=method)
            ywall = np.mean(
                [
                    np.interp(
                        wall,
                        [q["training_seconds"] for q in r["curve"]],
                        [q[metric] for q in r["curve"]],
                    )
                    for r in group
                ],
                0,
            )
            axes[i, 1].plot(wall, ywall, label=method)
        for j in [0, 1]:
            axes[i, j].set_ylabel(metric.replace("_", " "))
            axes[i, j].set_title(task)
            axes[i, j].legend(fontsize=7)
        axes[i, 0].set_xlabel("Contexts" if task == "T1" else "Primitive steps")
        axes[i, 1].set_xlabel("Training seconds (common observed range)")
    fig.tight_layout()
    fig.savefig(REPORT / "learning.png", dpi=150)
    plt.close(fig)
    valid = [r for r in seeds if r["status"] == "COMPLETE"]
    timing = dict(
        run_seconds_by_stage={
            stage: {
                field: sum(r[field] for r in valid if r["stage"] == stage)
                for field in [
                    "train_seconds",
                    "measured_eval_seconds",
                    "posterior_seconds",
                    "guide_seconds",
                    "density_seconds",
                    "backward_seconds",
                ]
            }
            for stage in sorted(set(r["stage"] for r in valid))
        },
        bc=read("bc.json"),
        mechanism_seconds=read("component_selection.json")["seconds"]
        + linear["seconds"],
        formal_compute_matched="NOT_RUN",
        common_observed_time=time_rows,
        peak_rss_mb=max((r["peak_rss_mb"] for r in rows), default=None),
    )
    write("timing.json", timing)
    complete = all(
        len(aggregate.get((task, method), {})) == 10
        for task, ms in lock["frozen_methods"].items()
        for method in ms
    )
    paper_best = min(
        (
            np.mean([r["AUC"] for r in aggregate.get(("T1", m), {}).values()])
            for m in PAPERS
            if aggregate.get(("T1", m))
        ),
        default=None,
    )
    winners = []
    for m in lock["champions"]:
        p = [r for r in pairs if r["task"] == "T1" and r["champion"] == m]
        if len(p) == 4 and all(
            r["n"] == 10 and r["mean"] > 0 and r.get("holm_p", 1.0) < 0.05 for r in p
        ):
            relative = (
                paper_best - np.mean([r["AUC"] for r in aggregate["T1", m].values()])
            ) / paper_best
            if relative >= C["T1_practical_gain"]:
                winners.append(m)
    code = (
        "SMALL_TASK_BASELINE_WIN"
        if winners and complete
        else "MECHANISM_SUPPORTED"
        if complete
        else "INCONCLUSIVE"
    )
    write(
        "decision.json",
        dict(
            decision=code,
            complete_confirmation=complete,
            T1_winners=winners,
            component_champions=lock["champions"],
            D_triggered=linear["D_triggered"],
            robot_baseline_superiority="NOT_TESTED",
            formal_compute_matched="NOT_RUN",
            gpu_pilot="DO_NOT_START",
            reason="Requires corrected and practically meaningful T1 wins, independent T2 support and a defensible contribution. See REVIEW_SUMMARY.",
        ),
    )
    report_text(aggregate, lock, pairs, complete, code)


def report_text(aggregate, lock, pairs, complete, code):
    md = [
        "# CPU gate v1 实测结果",
        "",
        f'判定为 **{code}**。确认矩阵完整={complete}。各 run 固定预算 {lock["selected_budget"]}。T1 的结果条件于共同 BC 初始化，训练种子为独立统计单位。T2 从零训练。机器人优越性为 NOT_TESTED。',
        "",
        "| 任务 | 方法 | 种子 | AUC 均值 ± SD | 初始 | 末尾 | 末尾成功率 | 成功步数 | 训练秒/seed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (task, method), group in sorted(aggregate.items()):
        rs = list(group.values())
        fmt = lambda name: f"{np.mean([r[name] for r in rs]):.4f}"
        aucs = [r["AUC"] for r in rs]
        last = [r["curve"][-1] for r in rs]
        succ = f'{np.mean([x["success"] for x in last]):.3f}' if task == "T2" else "—"
        goal = [x["goal_steps"] for x in last if x.get("goal_steps") is not None]
        goal_mean = f"{np.mean(goal):.2f}" if goal else "—"
        md.append(
            f'| {task} | {method} | {len(rs)} | {np.mean(aucs):.5f} ± {np.std(aucs,ddof=1):.5f} | {fmt("initialization")} | {fmt("final")} | {succ} | {goal_mean} | {fmt("train_seconds")} |'
        )
    md.extend(
        [
            "",
            "T1 AUC 为 regret，越低越好。T2 AUC 为折扣回报，越高越好。初始及末尾列为相应原始 reward/return。成功步数先在各 seed 的成功 episode 内平均，再跨 seed 平均。",
            "",
            "| 任务 | 候选 | 基线 | 配对均差（正值有利于候选） | 95% CI | Holm p |",
            "|---|---|---|---:|---|---:|",
        ]
    )
    for p in pairs:
        ci = ", ".join(f"{x:.5f}" for x in p["ci95"]) if p["ci95"] else "—"
        md.append(
            f"| {p['task']} | {p['champion']} | {p['baseline']} | {p['mean']} | {ci} | {p.get('holm_p')} |"
        )
    md.extend(
        [
            "",
            "[逐种子及时间](../../results/cpu_gate_v1/per_seed_results.csv) · [配对差与效应量](../../results/cpu_gate_v1/paired_comparisons.json) · [所有成本](../../results/cpu_gate_v1/timing.json)",
            "",
            "![学习曲线](learning.png)",
            "",
            "时间曲线只在共同观测区间内插值。正式等时追加训练记为 NOT_RUN。DPPO、ReinFlow、FPO 均为官方核心的小任务适配，保留的算法语义见协议。",
        ]
    )
    (REPORT / "RESULTS.md").write_text("\n".join(md) + "\n")
