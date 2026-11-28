"""Generate reports/figures from saved raw measurements only; never invent curves."""

import csv
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t as student_t
from psr.utils import ROOT, json_write
from psr.cli import configs

FIELDS = [
    "task",
    "method",
    "seed",
    "initial_success",
    "final_success",
    "success_auc",
    "steps_to_80",
    "primitive_env_steps",
    "train_wall_seconds",
    "eval_wall_seconds",
    "posterior_wall_seconds",
    "peak_vram",
    "status",
    "failure_reason",
]


def read_json(p, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def main():
    results = ROOT / "results"
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    figs = reports / "figures"
    figs.mkdir(exist_ok=True)
    rows = []
    curves = {}
    for c in configs("main"):
        out = results / "runs" / c["run_id"]
        s = read_json(
            out / "status.json", {"status": "NOT_RUN", "primitive_env_steps": 0}
        )
        m = read_json(out / "manifest.json", {})
        row = {k: None for k in FIELDS}
        row.update(
            task=c["task"],
            method=c["method"],
            seed=c["seed"],
            primitive_env_steps=s.get("primitive_env_steps", 0),
            status=s["status"],
            failure_reason=s.get("failure_reason"),
        )
        for k in [
            "train_wall_seconds",
            "eval_wall_seconds",
            "posterior_wall_seconds",
            "peak_vram",
        ]:
            row[k] = m.get(k)
        p = out / "eval_episodes.csv"
        if p.exists() and p.stat().st_size:
            raw = list(csv.DictReader(p.open()))
            grid = {}
            for r in raw:
                if r["deterministic"] == "True":
                    continue
                grid.setdefault(int(r["primitive_env_steps"]), []).append(r)
            x = np.array(sorted(grid))
            y = np.array([np.mean([int(r["success"]) for r in grid[n]]) for n in x])
            wall = np.array([float(grid[n][0]["train_wall_seconds"]) for n in x])
            if len(x):
                row["initial_success"] = float(y[0]) if x[0] == 0 else None
                row["steps_to_80"] = (
                    int(x[np.where(y >= 0.8)[0][0]])
                    if (y >= 0.8).any()
                    else "NOT_REACHED"
                )
                curves[(c["task"], c["method"], c["seed"])] = (x, y, wall)
                if (
                    s["status"] == "COMPLETE"
                    and x[-1] == c["primitive_steps"]
                    and x[0] == 0
                ):
                    row["final_success"] = float(y[-1])
                    row["success_auc"] = float(np.trapz(y, x) / c["primitive_steps"])
        rows.append(row)
    with (results / "main_comparison.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary = []
    paired = []
    for task in ["can", "square"]:
        for method in [c["method"] for c in configs("main")[:6]]:
            r = [r for r in rows if r["task"] == task and r["method"] == method]
            complete = [x for x in r if x["final_success"] is not None]
            d = {
                "task": task,
                "method": method,
                "completed_training_seeds": len(complete),
                "actual_primitive_steps": sum(x["primitive_env_steps"] for x in r),
                "status": ",".join(sorted(set(x["status"] for x in r))),
            }
            for metric in ["final_success", "success_auc"]:
                v = [x[metric] for x in complete]
                d[metric + "_mean"] = float(np.mean(v)) if v else None
                d[metric + "_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
            summary.append(d)
        for metric in ["final_success", "success_auc"]:
            for baseline in [
                "full_joint_exact",
                "terminal_only_exact",
                "reinflow_adapted",
                "fpo_adapted",
                "dppo_adapted",
            ]:
                diffs = []
                for seed in [0, 1, 2]:
                    a = next(
                        r
                        for r in rows
                        if r["task"] == task
                        and r["method"] == "psr_m4"
                        and r["seed"] == seed
                    )
                    b = next(
                        r
                        for r in rows
                        if r["task"] == task
                        and r["method"] == baseline
                        and r["seed"] == seed
                    )
                    if a[metric] is not None and b[metric] is not None:
                        diffs.append(a[metric] - b[metric])
                n = len(diffs)
                mu = float(np.mean(diffs)) if n else None
                half = (
                    float(
                        student_t.ppf(0.975, n - 1) * np.std(diffs, ddof=1) / np.sqrt(n)
                    )
                    if n > 1
                    else None
                )
                paired.append(
                    {
                        "task": task,
                        "baseline": baseline,
                        "metric": metric,
                        "paired_seeds": n,
                        "differences": diffs,
                        "mean_difference": mu,
                        "t95_interval": [mu - half, mu + half]
                        if half is not None
                        else None,
                    }
                )
    json_write(results / "seed_summary.json", summary)
    json_write(results / "paired_differences.json", paired)
    compute = []
    for task in ["can", "square"]:
        for seed in [0, 1, 2]:
            cs = {
                method: curves.get((task, method, seed))
                for method in [
                    "full_joint_exact",
                    "terminal_only_exact",
                    "psr_m4",
                    "reinflow_adapted",
                    "fpo_adapted",
                    "dppo_adapted",
                ]
            }
            if all(v is not None and len(v[0]) > 1 for v in cs.values()):
                end = min(v[2][-1] for v in cs.values())
                for method, (x, y, w) in cs.items():
                    compute.append(
                        {
                            "task": task,
                            "seed": seed,
                            "method": method,
                            "common_train_wall_seconds": float(end),
                            "success_at_common_time": float(np.interp(end, w, y)),
                            "actual_steps_at_common_time_interpolated": float(
                                np.interp(end, w, x)
                            ),
                            "note": "Linear interpolation strictly inside observed wall-time curve; evaluation time excluded.",
                        }
                    )
    json_write(results / "compute_matched.json", compute)
    # Training curves: annotate absence explicitly instead of drawing zero-success curves.
    for name, axis in [("success_vs_steps", 0), ("success_vs_time", 2)]:
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
        for task, ax in zip(["can", "square"], axs):
            count = 0
            for (ta, method, seed), v in curves.items():
                if ta == task:
                    ax.plot(v[axis], v[1], label=f"{method} seed{seed}", alpha=0.7)
                    count += 1
            ax.set(
                title=task,
                xlabel="Primitive training steps"
                if axis == 0
                else "Training wall seconds",
                ylabel="Success",
                ylim=(0, 1),
            )
            if not count:
                ax.text(
                    0.5,
                    0.5,
                    "BLOCKED_COMPUTE\nNo trained-policy measurements",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
            else:
                ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(figs / f"{name}.png", dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3))
    pp = [
        p
        for p in paired
        if p["baseline"] == "terminal_only_exact"
        and p["metric"] == "final_success"
        and p["paired_seeds"]
    ]
    if pp:
        for i, p in enumerate(pp):
            ax.scatter([i] * len(p["differences"]), p["differences"], label=p["task"])
        ax.axhline(0, color="gray")
        ax.legend()
    else:
        ax.text(
            0.5,
            0.5,
            "No paired robot-training seeds\nDifference is unmeasured",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set(ylabel="PSR - terminal_only final success")
    fig.tight_layout()
    fig.savefig(figs / "paired_difference.png", dpi=160)
    plt.close(fig)
    toy = read_json(results / "toy.json", {})
    frozen = read_json(results / "frozen_diagnostics.json", {})
    if toy:
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
        names = list(toy["gradient"])
        means = [toy["gradient"][n]["mean"] for n in names]
        vars = [toy["gradient"][n]["variance"] for n in names]
        se = [1.96 * np.sqrt(v / toy["N"]) for v in vars]
        axs[0].bar(range(len(names)), means, yerr=se)
        axs[0].axhline(1, color="red", ls="--")
        axs[0].set(ylabel="Gradient mean (95% MC interval)")
        axs[1].bar(range(len(names)), vars)
        axs[1].set(ylabel="Gradient sample variance")
        for ax in axs:
            ax.set_xticks(range(len(names)), names, rotation=20, ha="right", fontsize=8)
        fig.tight_layout()
        fig.savefig(figs / "toy_gradients.png", dpi=160)
        plt.close(fig)
        fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))
        for c in toy["long_chains"]:
            axs[0].plot(c["autocorrelation"], label=f'y={c["target_y"]}')
        axs[0].legend()
        axs[0].set(
            xlabel="Lag", ylabel="Scalar V autocorrelation", title="Long toy chains"
        )
        axs[1].bar(
            ["Toy M4", "Random MLP M4"],
            [
                toy["posterior"]["acceptance"],
                frozen.get("posterior", {}).get("acceptance_rate", 0),
            ],
        )
        axs[1].set(ylabel="Acceptance", ylim=(0, 1))
        if frozen:
            names = [r["method"] for r in frozen["methods"]]
            cost = [r["density_loss_backward_seconds"] for r in frozen["methods"]]
            axs[2].bar(names, cost)
            axs[2].bar(
                ["psr_m4"],
                [frozen["posterior_total_seconds"]],
                bottom=[cost[-1]],
                label="Posterior",
            )
            axs[2].legend()
            axs[2].tick_params(axis="x", rotation=22, labelsize=7)
        axs[2].set(ylabel="CPU seconds / batch512", title="Untrained model diagnostic")
        fig.tight_layout()
        fig.savefig(figs / "posterior_diagnostics.png", dpi=160)
        plt.close(fig)

    def fmt(v):
        return "—" if v is None else f"{v:.6f}" if isinstance(v, float) else str(v)

    env = read_json(results / "environment.json", {})
    parity = read_json(results / "parity.json", {})
    smoke = read_json(results / "env_smoke.json", [])
    downloads = read_json(results / "data_download.json", [])
    text = [
        "# PSR v0：实际结果",
        "",
        "**尚未完成 baseline 优越性验证。** 主实验缺少 CUDA GPU；下列空缺没有用 toy、随机策略或未完成 run 替代。",
        "",
        f"环境：{env.get('platform')}；Python {env.get('python','').split()[0] if env.get('python') else '?'}；PyTorch {env.get('torch')}；CUDA available={env.get('cuda_available')}。",
        "",
        "| task | method | 完整 RL seeds | 实际 primitive steps（总计） | final success mean | AUC mean | status |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for d in summary:
        text.append(
            "| "
            + " | ".join(
                fmt(d[k])
                for k in [
                    "task",
                    "method",
                    "completed_training_seeds",
                    "actual_primitive_steps",
                    "final_success_mean",
                    "success_auc_mean",
                    "status",
                ]
            )
            + " |"
        )
    text += [
        "",
        "完整逐 seed 表：[main_comparison.csv](../results/main_comparison.csv)。`0 steps` 是执行计数，成功率缺失为 —。未达到 80% 写 NOT_REACHED；未运行不计算该指标。",
        "",
        "## 数学验证（CPU，独立旧 rollout）",
        "",
        "| estimator | gradient mean | sample variance | 理论 mean / variance |",
        "|---|---:|---:|---|",
    ]
    for n, d in toy.get("gradient", {}).items():
        text.append(
            f'| {n} | {d["mean"]:.6f} | {d["variance"]:.6f} | {d["target_mean"]} / {d["target_variance"]} |'
        )
    if toy:
        p = toy["posterior"]
        text += [
            "",
            f"N={toy['N']:,}；pCN M4 acceptance={p['acceptance']:.6f}；条件 residual variance={p['conditional_residual_variance']:.6f}（理论0.5）；ratio mean error={p['ratio_mean_error']:.6g}，95% MC interval={p['ratio_error_95_mc_interval']}。相关 M4 样本不等于4个独立样本。",
        ]
    if frozen:
        text += [
            "",
            f"未训练 MLP 诊断：acceptance={frozen['posterior']['acceptance_rate']:.6f}，suffix RMS movement={frozen['posterior']['suffix_movement']:.6f}，posterior batch512 CPU cost={frozen['posterior_total_seconds']:.6f}s。梯度投影和逐方法耗时见 [原始诊断](../results/frozen_diagnostics.json)，这些不是机器人训练结果。",
        ]
    text += ["", "## 上游与环境验证", ""]
    for name, d in parity.items():
        if isinstance(d, dict) and d.get("status"):
            text.append(f"- {name}: {d}")
    for d in smoke:
        text.append(f'- {d["task"]} real environment smoke: {d}')
    for d in downloads:
        text.append(
            f'- {d["task"]} MH data: {d["status"]}'
            + (
                f'; {d.get("error")}'
                if d.get("error")
                else f'; trajectories={d["audit"]["trajectories"]}, transitions={d["audit"]["transitions"]}'
            )
        )
    text += [
        "",
        "## 工程 smoke（不进入主矩阵）",
        "",
        "| task | BC family | optimizer steps | validation loss | status |",
        "|---|---|---:|---:|---|",
    ]
    for task in ["can", "square"]:
        for family in ["flow", "diffusion"]:
            bc = read_json(results / f"{task}_{family}_bc_smoke_2/status.json", {})
            if bc:
                text.append(
                    f"| {task} | {family} | {bc['steps']} | {bc['best_validation_loss']:.6f} | {bc['status']} |"
                )
    engineering = read_json(results / "runner_smoke.json", [])
    text += [
        "",
        "以下短运行使用2步BC初始化，验证真实runner、sampler/loss与恢复路径。不能用这些episode结果比较算法优劣。",
        "",
    ]
    for r in engineering:
        text.append(
            f"- {r['method']}: {r.get('status',r.get('error'))}; 恢复/连续actor最大差={r.get('resumed_vs_continuous_actor_max_abs')}。"
        )
    text += [
        "",
        "初始失败尝试的原始记录全部保留。真实Can/Square环境恢复验证、依赖导入、headless进程继承问题与修复见 validation_issues.json 及 *_failed.* / *_restore_mismatch.*。正式BC100k、K1/2/4初始化完整评估、131072-step六方法pilot、冻结BC梯度诊断、主矩阵和同时间扩展均未完成。",
    ]
    text += [
        "",
        "## 结论边界",
        "",
        "| 判断 | 状态 | 证据 |",
        "|---|---|---|",
        "| implementation_correctness | 支持（已测范围） | CPU 数学与 core parity，完整 GPU 训练尚未验证 |",
        "| posterior_mechanism_evidence | 支持（toy 层面） | stationary posterior / ratio / biased mask 诊断 |",
    ]
    for k in [
        "advantage_over_terminal_only",
        "advantage_over_reinflow",
        "advantage_over_fpo",
        "advantage_over_dppo",
        "interaction_efficiency",
        "compute_efficiency",
    ]:
        text.append(f"| {k} | 未完成 | 无完整机器人训练 seeds；不能判定 |")
    text += [
        "",
        "三 seed 属探索性比较，固定 BC，不包含预训练 seed 不确定性。训练 seed 是统计单位；评估 episodes 不是独立训练实验。相同交互和时间预算均暂无可比较机器人数据，因此不能判断两者结论是否一致。",
        "",
        "## 图",
        "",
    ]
    for name in [
        "success_vs_steps",
        "success_vs_time",
        "paired_difference",
        "posterior_diagnostics",
        "toy_gradients",
    ]:
        text.append(f"![{name}](figures/{name}.png)")
    (reports / "results.md").write_text("\n".join(text) + "\n")
    if toy:
        terminal_variance = toy["psr_gradient"]["1"]["variance"]
        psr_variance = toy["psr_gradient"]["4"]["variance"]
        decision = [
            "# PSR v0 研究决策",
            "",
            "**尚未完成 baseline 优越性验证。建议只继续一轮受限的公平pilot，不建议当前就扩大投入或宣称论文竞争力。**",
            "",
            f"已经证明的范围：解析toy与实现相符；full/terminal梯度均值{toy['gradient']['full_joint']['mean']:.6f}、方差{terminal_variance:.6f}，all-step mask均值0显示偏差，解析marginal方差{toy['gradient']['exact_marginal']['variance']:.6f}。pCN从原rollout条件样本开始，ratio平均误差的MC区间覆盖0；固定上游的核心loss/gradient parity通过。真实23/7维环境、MH数据、极短BC和工程runner的验证结果单列，不证明机器人收益。",
            "",
            f"负面机制信号：rho=.15、M4的toy梯度方差{psr_variance:.6f}，相对M1仅下降{100*(1-psr_variance/terminal_variance):.2f}%；并未接近独立后验平均的理想收益。固定目标长链12000样本的scalar ESS仅约84–117，高acceptance仍有强相关。随机未训练MLP上的末层投影诊断也只能作为开发线索。",
            "",
            "terminal_only、ReinFlow、FPO、DPPO目前都尚未被PSR在Can/Square上超过；没有完整机器人训练seed可用于判断。相同交互预算和相同训练时间预算的结论均未知，不能称二者一致或不一致。",
            "",
            "当前主要执行阻断是没有可访问的CUDA GPU/已配置远程worker；本机Apple M3的MPS不是本工程已验证的CUDA训练路径。工程检查还确实发现并修复了旧Robomimic导入、macOS OpenGL、环境controller/observable/solver恢复及headless变量继承问题；所有失败保留。机制方面最值得怀疑的是短pCN链混合带来的收益太小，额外前向/重建可能使同时间效率更差，目前不能排除ratio不稳定或BC初始化问题。",
            "",
            "下一步最有信息量：在一张授权GPU上先完成匹配的flow/diffusion BC与K1/2/4初始化评估，再按Can seed97的完整六方法公平pilot测量。优先判断PSR相对terminal_only的收益是否足以支付posterior开销，同时修复论文baseline失配。每方法最多3候选、等预算，开发seed独立，正式测试前冻结配置。若仅胜prefix-mask或full-joint，不能作为继续大规模PSR投入的理由。",
            "",
            "只有pilot显示可辨认机制收益和可接受成本后，再启动2任务×6方法×3seed的1M主矩阵；三seed仍仅探索，且固定BC未覆盖预训练不确定性。所有完整主结果目前为BLOCKED_COMPUTE，未用toy或短smoke冒充。",
            "",
            "精确续跑命令见README；当前没有FROZEN.json，不能跳过pilot审计直接宣称主比较完成。",
        ]
        (reports / "research_decision.md").write_text("\n".join(decision) + "\n")
    print("\n".join(text[:22]))


if __name__ == "__main__":
    main()
