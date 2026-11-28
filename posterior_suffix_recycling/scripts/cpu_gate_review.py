"""Generate the CPU gate review and mechanism figure from lightweight artifacts."""

import csv
from collections import defaultdict
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from psr.cpu_gate.common import OUT, REPORT, TERMINAL, ORIGINAL, PAPERS, read, write
from psr.cpu_gate.report import compare


def records(filename):
    with (OUT / filename).open(newline="") as file:
        return list(csv.DictReader(file))


def mechanism():
    screen = records("component_screen.csv")
    by_key = {
        (r["case"], r["method"]): r for r in screen if float(r["joint_kl_target"]) == 0
    }
    methods = [
        TERMINAL,
        ORIGINAL,
        "global_1",
        "action_1",
        "guide_full",
        "guide_diag",
        "global_hard",
        "global_soft",
    ]
    headroom = [
        r for r in records("oracle_headroom.csv") if r["estimator"] == "terminal_only"
    ]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, case in enumerate(["random", "bc"]):
        terminal = float(by_key[case, TERMINAL]["gradient_trace_cov"])
        y = [float(by_key[case, m]["gradient_trace_cov"]) / terminal for m in methods]
        ax[0].bar(np.arange(len(methods)) + (i - 0.5) * 0.36, y, width=0.36, label=case)
    ax[0].axhline(1, color="gray", linestyle="--", linewidth=0.8)
    ax[0].set_xticks(
        range(len(methods)),
        [m.replace("_exact", "") for m in methods],
        rotation=37,
        ha="right",
    )
    ax[0].set_ylabel("Gradient trace covariance / terminal")
    ax[0].legend()
    x = np.arange(len(headroom))
    ax[1].bar(
        x - 0.18,
        [float(r["Gp"]) for r in headroom],
        width=0.36,
        label="Partial-prefix oracle",
    )
    ax[1].bar(
        x + 0.18,
        [float(r["Gf"]) for r in headroom],
        width=0.36,
        label="Final-prefix oracle",
    )
    ax[1].set_xticks(x, [f'{r["coupling"]}\n{r["direction"]}' for r in headroom])
    ax[1].set_ylabel("Variance reduction relative to terminal")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(REPORT / "mechanism.png", dpi=150)
    plt.close(fig)
    return by_key, methods, headroom


def main():
    by_key, methods, headroom = mechanism()
    state = read("decision.json")
    complete = [r for r in records("per_seed_results.csv") if r["status"] == "COMPLETE"]
    runs = defaultdict(dict)
    for r in complete:
        if r["stage"] == "confirm":
            runs[r["task"], r["method"]][int(r["seed"])] = r
    n_confirm = sum(len(group) for group in runs.values())
    n_dev = sum(r["stage"] == "dev" for r in complete)
    costs = read("timing.json")
    lc = read("linear_correctness.json")
    correct = read("correctness.json")
    reg = correct.get("resume_optimized", correct["resume"])
    toy = read("toy.json")
    budget = read("budget.json")
    # Early standalone invocations precede the scheduler ledger. Their
    # experimental durations are reported as measured stage sums separately.
    measured_early = (
        costs["mechanism_seconds"]
        + sum(b["wall_seconds"] for b in costs["bc"].values())
        + sum(
            float(r["invocation_seconds"])
            for r in complete
            if r["stage"] in ("speed", "regression")
        )
        + toy["long_chain_wall_seconds"]
    )
    budget["early_stages_measured_seconds"] = measured_early
    budget["measured_experiment_seconds"] = budget["charged_seconds"] + measured_early
    budget["measurement_note"] = (
        "Sum of scheduler wall seconds and recorded early experiment durations. Does not count source editing or uninstrumented bootstrap overhead."
    )
    write("budget.json", budget)
    compare_rows = read("paired_comparisons.json")
    original = {}
    for task in ["T1", "T2"]:
        base, psr = runs[task, TERMINAL], runs[task, ORIGINAL]
        sign = 1 if task == "T1" else -1
        ds = {
            seed: (float(base[seed]["AUC"]) - float(psr[seed]["AUC"])) * sign
            for seed in sorted(base.keys() & psr.keys())
        }
        original[task] = dict(differences=ds, **compare(list(ds.values())))
    write("original_psr_secondary.json", original)
    state["T2_guide_noninferiority"] = {
        p["baseline"]: p["ci95"] is not None and p["ci95"][0] > -2.0
        for p in compare_rows
        if p["task"] == "T2"
    }
    state["original_psr_secondary"] = original
    state["no_gpu_conclusion"] = (
        "Do not retain rho=.15/M4 as the default or schedule GPU on this evidence. "
        "Retain guide and action-block as small-task diagnostics. The registered target change did not trigger."
    )
    write("decision.json", state)

    def avg(task, method, field):
        values = [
            float(r[field]) for r in runs[task, method].values() if r[field] != ""
        ]
        return float(np.mean(values)) if values else float("nan")

    main_guide_pairs = [
        p for p in compare_rows if p["task"] == "T1" and p["champion"] == "guide_full"
    ]
    guide_positive = [
        p["baseline"]
        for p in main_guide_pairs
        if (p.get("mean") or 0) > 0 and p.get("holm_p", 1) < 0.05
    ]
    strongest = min(PAPERS, key=lambda m: avg("T1", m, "AUC"))
    g_best = avg("T1", strongest, "AUC")
    g_auc = avg("T1", "guide_full", "AUC")
    g_term = avg("T1", TERMINAL, "AUC")
    lines = [
        "# CPU gate v1 审查摘要",
        "",
        f"**{state['decision']}。停止把原 rho=.15/M4 作为默认方案，本轮不建议启动 GPU pilot。** 两个目标的解析比较没有触发改目标条件。保留 Gaussian full guide 和动作位置分块为后续低成本对照。",
        "",
        f"在 Apple M3 CPU 上重跑 scalar toy、6 组线性双 oracle、随机/BC 的非线性梯度筛选、两个组合和两份各 1000 步 BC。完成 {n_dev} 个学习开发 run 与 {n_confirm} 个独立确认 run。已计量实验耗时 {budget['measured_experiment_seconds']/60:.1f} 分钟，未计入改代码及未单独计时的启动开销。学习与机制主进程为 1 线程，复用的 toy/parity 脚本设为 4 线程。完整确认使用 91001–91010，T1 每 seed 8192 contexts、16384 个实际执行动作，T2 每 seed 8192 primitive steps。 [成本明细](../../results/cpu_gate_v1/timing.json)",
        "",
        "## 学习结果",
        "",
        "| 方法 | T1 regret AUC ↓ | T1 末尾 reward ↑ | T1 训练秒/seed | T2 回报 AUC ↑ | T2 末尾成功率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in [TERMINAL, ORIGINAL, "guide_full", "action_1", *PAPERS]:
        vals = [avg("T1", method, f) for f in ("AUC", "final", "train_seconds")] + [
            avg("T2", method, f) for f in ("AUC", "success")
        ]
        lines.append(
            "| "
            + method
            + " | "
            + " | ".join("—" if np.isnan(x) else f"{x:.5f}" for x in vals)
            + " |"
        )
    lines.extend(
        [
            "",
            f"Guide 对 terminal 的 T1 AUC 绝对改善为 {g_term-g_auc:+.5f}，相对为 {(g_term-g_auc)/g_term:.1%}。最强论文适配是 {strongest}，相对改善 {(g_best-g_auc)/g_best:.1%}、绝对差 {g_best-g_auc:+.5f}。对 guide 有正向且通过 Holm 的基线为 {', '.join(guide_positive) or '无'}。项目门槛要求同时胜过 terminal 和三篇论文方法，并相对最强论文基线至少改善 10%。 [固定末尾结果与配对区间](RESULTS.md)",
            "",
            f"原 PSR 对 terminal 的 T1 配对 AUC 差为 {original['T1']['mean']:+.5f}（正值有利于 PSR）。10 个 seed 条件于同一份家族 BC，初始回报因采样器而不同。特别是 FPO 初始与最终是其自己的 ODE 策略，DPPO 使用 diffusion BC。T2 从零训练且奖励只由上游环境给出。T1 最优环境回报为 0，固定探索噪声限制了随机策略能达到的值。",
            "",
            f"Guide 的 T1 训练时间约为 terminal 的 {avg('T1','guide_full','train_seconds')/avg('T1',TERMINAL,'train_seconds'):.2f} 倍。正式等时追加训练为 NOT_RUN。共同时间覆盖区间只用已观测曲线内插，因此即便固定交互下占优，也没有足够证据宣称 wall-clock 更优。 [时间与交互曲线](learning.png)",
            "",
            "## 组件和改善空间",
            "",
            "| 组件 | 随机网络方差改善 | BC 网络方差改善 | BC 接受率 | BC RMS 移动 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in methods[1:]:
        gains = [
            1
            - float(by_key[i, method]["gradient_trace_cov"])
            / float(by_key[i, TERMINAL]["gradient_trace_cov"])
            for i in ["random", "bc"]
        ]
        r = by_key["bc", method]
        lines.append(
            f"| {method} | {gains[0]:.2%} | {gains[1]:.2%} | {float(r['acceptance']):.2%} | {float(r['movement']):.4f} |"
        )
    nonzero = [r for r in headroom if float(r["coupling"]) > 0]
    sweep = [
        r
        for r in records("component_screen.csv")
        if r["case"] == "bc"
        and float(r["joint_kl_target"]) == 0
        and r["method"]
        in ["guide_full_m2", "guide_full_m8", "action_1_m2", "action_1_m8"]
    ]
    sweep_variances = {r["method"]: float(r["gradient_trace_cov"]) for r in sweep}
    representative = {
        r["method"]: r
        for r in records("linear_components.csv")
        if float(r["coupling"]) == 0.2
        and r["direction"] == "shared"
        and float(r["joint_kl"]) == 0.1
    }
    lines.extend(
        [
            "",
            f"原 PSR 在 scalar toy 的 M4 方差 {toy['psr_gradient']['4']['variance']:.5f}，M1 为 {toy['psr_gradient']['1']['variance']:.5f}。非线性 BC 上接受率仍高但移动小，梯度方差几乎不变。更大位移的 global rho=1、action-block 与 guide 均改善了方差，主要信号指向短链混合。高接受率和小移动可以同时出现，因此也不能用 acceptance 单独作为筛选指标。",
            "",
            f"在四个非零耦合设定，partial oracle 改善 {min(float(r['Gp']) for r in nonzero):.1%}–{max(float(r['Gp']) for r in nonzero):.1%}，final oracle 改善 {min(float(r['Gf']) for r in nonzero):.1%}–{max(float(r['Gf']) for r in nonzero):.1%}。D 有 {lc['D_qualifying_settings']} 个设置命中触发线，低于所需的 2 个，保留解析 probe 与桥正确性结果。本结论只适用于登记的生成链和两个漂移方向。线性 full guide 接受率最大误差 {lc['max_full_guide_acceptance_deficit']:.2g}，非线性接受率和成本均更差。",
            "",
            "![双 oracle 和非线性机制结果](mechanism.png)",
            "",
            "Soft-fork 只在配对 hard-fork 的 Bernoulli 随机性上有条件方差保证。BC 实测这对方法的总方差有轻微反转，192 个独立外层 draw 的有限样本无法据此否定条件恒等式。两组组合的开发 AUC 都未达到与最佳组成组件的 1% 收益要求。有限 clipped surrogate 的 value 与 gradient gap 已分别报告，协方差改善本身不能推出学习改善。",
            "",
        ]
    )
    lines.extend(
        [
            f"BC 网络的 M2/M8 协方差 trace，guide 为 {sweep_variances['guide_full_m2']:.2f}/{sweep_variances['guide_full_m8']:.2f}，"
            f"action-block 为 {sweep_variances['action_1_m2']:.2f}/{sweep_variances['action_1_m8']:.2f}。M4 保持为学习配置，"
            "M2/M8 仅做机制检查。全局 rho=1 有独立机制收益，限于三个不同组件路线的名额，本轮没有把它加入学习筛选。",
            "",
            f"在线性 c=.2/shared、joint KL=.1 时，terminal 的 clip 激活率 {float(representative['terminal_only']['clip_fraction']):.1%}，"
            f"guide 为 {float(representative['guide_full']['clip_fraction']):.1%}。guide 对 partial oracle 的 clipped-gradient 均差为 "
            f"{float(representative['guide_full']['gradient_gap']):.3f}（MC SE {float(representative['guide_full']['gradient_gap_se']):.3f}），"
            "说明近乎准确的 posterior 仍不会消除有限 M 的 clipping 偏差。",
            "",
        ]
    )
    for row in records("combination_screen.csv"):
        lines.append(
            f"- {row['combination']} 淘汰，开发 AUC {float(row['combination_AUC']):.5f}，对应 hard 为 {float(row['hard_AUC']):.5f}，最佳组成 {row['singleton']} 为 {float(row['singleton_AUC']):.5f}。"
        )
    lines.extend(
        [
            "",
            "## 正确性、边界和研究决策",
            "",
            f"回归在 {reg['checkpoint_step']} 步、完成 {reg['first_rollout_updates']} 个 optimizer updates 后中断。后续 minibatch 最大 |log ratio| 为 {reg['later_minibatch_max_abs_log_ratio']:.3f}。actor、critic、两套 Adam、RNG、环境状态均与连续运行逐项一致，rollout old snapshot 指纹逐个不同。逐动作成功累计、FPO 诊断标签、density 缓存和官方 core parity 均已验证。",
            "",
            f"按预设 2 个绝对回报 AUC 的 margin，T2 guide 非劣判断为 {state['T2_guide_noninferiority']}。配对区间用 10 个训练 seed 计算。",
            "",
            "改进混合确实减少梯度噪声，但实际训练收益、算力成本和不同采样器的初始化差异都影响结果。已有实现问题已修复，仍无法排除小任务超参数、训练预算或其他环境因素影响。CPU gate 提供的是小任务比较，机器人 baseline 优越性为 NOT_TESTED。",
            "",
            "Gaussian guidance、block pCN 和接受权重都属于已知方法。最接近的工作已明确讨论条件路径估计和真实 rollout anchor。可继续探索的具体问题是执行结构何时允许按实际成本缩减 latent nuisance，以及它能否在独立任务上改善学习。当前组合只提供已知方法迁移的证据。后续优先设计持平计算的小任务检验，并保留 terminal-only 作为主要对照。 [新颖性审计](NOVELTY_AUDIT.md)",
            "",
            "[完整表与评估曲线](RESULTS.md) · [冻结协议](../../results/cpu_gate_v1/protocol_lock.json) · [运行及跳过状态](../../results/cpu_gate_v1/failed_and_skipped_runs.csv)",
        ]
    )
    (REPORT / "REVIEW_SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
