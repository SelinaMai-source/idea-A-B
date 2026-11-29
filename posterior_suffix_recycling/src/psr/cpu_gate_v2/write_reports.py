"""Build Markdown tables and traceable decisions from measured data."""

from collections import Counter, defaultdict
from statistics import mean, median

from psr.cpu_gate.common import TERMINAL
from psr.utils import ROOT

from .experiment import csv_rows, load
from .runner import C, E, F, G, OUT
from .summary import find_pair, schedule_summary

REPORT = ROOT / "reports/cpu_gate_v2"
RAW = "../../results/cpu_gate_v2/"


def number(value, digits=4):
    if value is None or value == "":
        return "—"
    return f"{float(value):.{digits}f}"


def percent(value):
    return "—" if value is None or value == "" else f"{100*float(value):.1f}%"


def table(columns, rows):
    return "\n".join(
        [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def article(name, parts):
    (REPORT / name).write_text("\n\n".join(parts) + "\n")


def groups(rows, stage, task, protocol):
    output = defaultdict(list)
    for row in rows:
        if (
            row["stage"] == stage
            and row["task"] == task
            and row["protocol"] == protocol
        ):
            output[row["method"]].append(row)
    return output


def avg(rows, key):
    values = [r[key] for r in rows if r[key] is not None and r["status"] == "COMPLETE"]
    return mean(values) if values else None


def ranking(block, task):
    return sorted(
        block,
        key=lambda m: (
            avg(block[m], "primary_auc") is None,
            (avg(block[m], "primary_auc") or 0) * (1 if task == "T1" else -1),
        ),
    )


def interval(p):
    return (
        "—"
        if not p or not p["ci95"]
        else f"[{number(p['ci95'][0])}, {number(p['ci95'][1])}]"
    )


def paired_table(pairs, task, lock):
    rows = []
    for p in pairs:
        if (
            p["stage"] != "confirm"
            or p["protocol"] != "A"
            or p["task"] != task
            or p["family"] != "primary"
        ):
            continue
        rows.append(
            [
                p["candidate"],
                p["baseline"],
                p["n"],
                number(p["mean"]),
                interval(p),
                percent(p["relative_improvement"]),
                number(p["dz"], 3),
                number(p.get("holm_p")),
                number(p["final_performance"]["mean"]),
                interval(p["final_performance"]),
                percent(p["final_success"]["mean"]) if p["final_success"] else "—",
            ]
        )
    return table(
        [
            "候选",
            "对照",
            "配对 n",
            "AUC 差",
            "95% CI",
            "相对改善",
            "配对 d",
            "Holm p",
            "末值差",
            "末值差 95% CI",
            "success 差",
        ],
        rows,
    )


def formal(rows, pairs, lock, task, protocol):
    block = groups(rows, "confirm", task, protocol)
    names = ranking(block, task)
    terminal = avg(block[TERMINAL], "primary_auc") if TERMINAL in block else None
    fpo = avg(block["fpo_adapted"], "primary_auc") if "fpo_adapted" in block else None
    output = []
    champion = (lock or {}).get("task_champions", {}).get(task)
    for m in names:
        group = block[m]
        primary = avg(group, "primary_auc")
        paired = find_pair(pairs, task, champion, m, protocol=protocol)
        n = sum(r["status"] == "COMPLETE" for r in group)
        values = [
            m,
            number(avg(group, "initial")),
            number(avg(group, "final")),
            number(avg(group, "improvement")),
            number(primary),
        ]
        if task == "T1":
            values += [
                percent((terminal - primary) / terminal)
                if terminal and primary is not None
                else "—",
                percent((fpo - primary) / fpo) if fpo and primary is not None else "—",
            ]
        else:
            values += [
                percent(avg(group, "final_success")),
                percent(avg(group, "success_auc")),
            ]
        values += [
            number(avg(group, "training_seconds"), 2),
            n,
            number(paired.get("holm_p")) if paired else "—",
        ]
        output.append(values)
    columns = [
        "方法",
        "初值",
        "末值",
        "学习改善",
        "Regret-AUC" if task == "T1" else "Return-AUC",
    ]
    columns += (
        ["相对 Terminal", "相对 FPO"]
        if task == "T1"
        else ["末值 success", "Success-AUC"]
    )
    return table(columns + ["训练秒", "完成 n", "任务候选对该方法 Holm p"], output)


def time_table(rows, task):
    block = groups(rows, "time", task, "A")
    output = []
    for m in ranking(block, task):
        rs = block[m]
        output.append(
            [
                m,
                number(avg(rs, "time_budget"), 2),
                number(avg(rs, "training_seconds"), 3),
                number(avg(rs, "evaluation_seconds"), 3),
                number(avg(rs, "end_to_end_seconds"), 3),
                number(avg(rs, "time_overshoot"), 3),
                number(avg(rs, "interactions"), 0),
                number(avg(rs, "optimizer_steps"), 0),
                number(avg(rs, "final")),
                percent(avg(rs, "final_success")),
                number(avg(rs, "primary_auc")),
                percent(avg(rs, "guide_fraction")),
                percent(avg(rs, "posterior_fraction")),
                f"{sum(r['status']=='COMPLETE' for r in rs)}/{len(C['confirmation_seeds'])}",
            ]
        )
    return table(
        [
            "方法",
            "预算秒",
            "实际秒",
            "评估秒",
            "端到端秒",
            "超时秒",
            "交互",
            "Adam steps",
            "末值",
            "末值 success",
            "Time AUC",
            "Guide 占比",
            "Posterior 占比",
            "完成 n",
        ],
        output,
    )


def schedule_table(rows):
    schedules = schedule_summary(rows)
    families = defaultdict(list)
    for r in schedules:
        families[r["task"], r["protocol"], r["method"], r["schedule"]].append(r)
    output = []
    for key, all_lr in families.items():
        valid = [r for r in all_lr if r["complete"] == len(C["development_seeds"])]
        if not valid:
            continue
        row = min(
            valid, key=lambda r: r["primary_auc"] * (1 if r["task"] == "T1" else -1)
        )
        output.append(
            [
                *key,
                number(row["lr"], 4),
                number(row["initial"]),
                number(row["final"]),
                number(row["improvement"]),
                number(row["primary_auc"]),
                number(row["training_seconds"], 2),
                number(row["optimizer_steps"], 0),
                row["complete"],
            ]
        )
    return table(
        [
            "任务",
            "协议",
            "方法",
            "日程",
            "LR",
            "初值",
            "末值",
            "改善",
            "主 AUC",
            "训练秒",
            "Adam steps",
            "n",
        ],
        output,
    )


def combo_table():
    source = (
        csv_rows("combination_screen.csv")
        if (OUT / "combination_screen.csv").exists()
        else []
    )
    return table(
        [
            "任务",
            "组合",
            "单组件 A",
            "单组件 B",
            "候选数 M",
            "最佳单组件 AUC",
            "组合 AUC",
            "相对增益",
            "时间倍数",
            "配对胜出",
            "判断",
        ],
        [
            [
                r["task"],
                r["combination"],
                r["constituent_a"],
                r["constituent_b"],
                r["M"],
                number(r.get("best_singleton_auc")),
                number(r.get("combination_auc")),
                percent(r.get("relative_gain")),
                number(r.get("train_time_ratio")),
                r.get("paired_wins") or "—",
                r["status"],
            ]
            for r in source
        ],
    )


def mechanism_table(records, task, case):
    rows = []
    shortlist = (
        load("mechanism_selection.json").get(task, {})
        if (OUT / "mechanism_selection.json").exists()
        else {}
    )
    for r in records:
        if r["task"] != task or r["case"] != case or r["K"] != "2":
            continue
        m = r["method"]
        state = "工程对照"
        if m in E:
            state = "进入学习" if m in shortlist.get("E", []) else "仅机制"
        if m in F:
            state = "进入学习" if m == shortlist.get("F") else "机制及组合对照"
        if m == G:
            state = "进入学习"
        rows.append(
            [
                m,
                r.get("mathematical_correctness") or "近似参考",
                number(r["gradient_trace_cov"]),
                number(r.get("gradient_mean_gap_norm")),
                number(r.get("ratio_rmse")),
                number(r.get("clipped_gradient_rmse")),
                percent(r.get("acceptance")),
                number(r.get("movement")),
                number(r.get("weight_concentration")),
                number(r["total_probe_seconds"], 3),
                state,
            ]
        )
    return table(
        [
            "组件",
            "正确性",
            "梯度协方差迹",
            "均值梯度差",
            "Ratio RMSE",
            "Clipped-gradient RMSE",
            "接受率",
            "移动",
            "权重集中度",
            "总秒",
            "筛选",
        ],
        rows,
    )


def claims_table(decision):
    descriptions = {
        "implementation_correctness": (
            "解析 identities、端到端 parity、bitwise resume 与缓存拒绝",
            "当前覆盖两种 CPU 任务",
            "工程断言",
        ),
        "mechanism_evidence": (
            "BC 策略 full-gradient covariance 与独立 outer draws",
            "有限状态 raw 参考有 MC 不确定性",
            "H/K 对照与配对 SE",
        ),
        "execution_specific_evidence": (
            "K=H 时 raw suffix 估计器退化",
            "中间生成路径与动作效果可能仍有影响",
            "K1、K2、K4",
        ),
        "interaction_efficiency": (
            "真实 32768 交互 AUC",
            "需要同时超过最强论文 baseline 和便宜严格对照",
            "配对区间与 Holm",
        ),
        "compute_efficiency": (
            "真实固定秒数重复训练",
            "慢方法通过更少 updates 消耗相同时间",
            "配对区间与 Holm",
        ),
        "cross_task_generalization": (
            "T2 FPO 对照",
            "样本区间可能跨越非劣界",
            "0.5 AUC 和 5pp margin",
        ),
        "novelty_and_research_value": (
            "执行前缀的 nuisance 假设",
            "E/F/G 核心工具均有文献先例",
            "既有工作与实际性能",
        ),
        "robot_baseline_superiority": ("CPU 工作范围", "缺少机器人完整训练", "未测试"),
    }
    rows = []
    for key, items in decision["claims"].items():
        description = descriptions.get(
            key, ("独立确认 AUC", "主差值可能很小或反向", "配对区间与 Holm")
        )
        source = items["source"].split("; ")[0]
        link = source if source.startswith("../../") else RAW + source
        rows.append([key, *description, items["status"], f"[数据]({link})"])
    return table(["主张", "证据", "反证或限制", "统计", "判断", "位置"], rows)


def comparison_notes(pairs, lock):
    if not lock:
        return "正式设置待冻结。"
    sentences = []
    for task, candidate in lock["task_champions"].items():
        p = find_pair(pairs, task, candidate, "fpo_adapted")
        time_p = find_pair(pairs, task, candidate, "fpo_adapted", "time")
        if p and p["n"]:
            sentences.append(
                f"- {task} 候选 `{candidate}` 相对 FPO 的等交互 AUC 改善为 {number(p['mean'])}，"
                f"95% CI {interval(p)}，Holm p {number(p.get('holm_p'))}。"
            )
        if time_p and time_p["n"]:
            sentences.append(
                f"- {task} 候选 `{candidate}` 相对 FPO 的等时间 AUC 改善为 {number(time_p['mean'])}，"
                f"95% CI {interval(time_p)}，Holm p {number(time_p.get('holm_p'))}。"
            )
    return "\n".join(sentences) or "正式种子已注册。配对区间待对应运行完成。"


def main_tradeoffs(pairs, lock):
    if not lock:
        return "正式对照待冻结。"
    lines = []
    champ = lock["task_champions"]["T1"]
    for protocol in ("A", "B"):
        term = find_pair(pairs, "T1", champ, TERMINAL, protocol=protocol)
        global_one = find_pair(pairs, "T1", champ, "global_1", protocol=protocol)
        guide = find_pair(pairs, "T1", champ, "guide_full", protocol=protocol)
        if all(p and p["n"] for p in (term, global_one, guide)):
            lines.append(
                f"- T1 协议 {protocol} 中，{champ} 相对 Terminal 的 Regret-AUC 改善为 "
                f"{percent(term['relative_improvement'])}（Holm p {number(term.get('holm_p'))}）。"
                f"相对 global_1 与 full guide 的配对差分别为 {number(global_one['mean'],6)} 和 "
                f"{number(guide['mean'],6)}，Holm p 分别为 {number(global_one.get('holm_p'))} 和 {number(guide.get('holm_p'))}。"
            )
    time_term = find_pair(pairs, "T1", champ, TERMINAL, "time")
    if time_term and time_term["n"]:
        lines.append(
            f"- T1 等时间相对 Terminal 的 Regret-AUC 配对改善为 {number(time_term['mean'],6)}，"
            f"95% CI {interval(time_term)}。低成本控制的优势约束了共享 guide 的投入价值。"
        )
    effect_a = find_pair(pairs, "T2", G, TERMINAL, protocol="A")
    effect_b = find_pair(pairs, "T2", G, TERMINAL, protocol="B")
    if all(p and p["n"] for p in (effect_a, effect_b)):
        lines.append(
            f"- T2 中，G 的等交互 Return-AUC 差在论文协议为 {number(effect_a['mean'],3)}，"
            f"95% CI {interval(effect_a)}。共同 LR 的机制协议差值为 {number(effect_b['mean'],3)}，"
            f"95% CI {interval(effect_b)}。可归因于评分变更的证据仍不确定。"
        )
    for task in ("T1", "T2"):
        global_time = find_pair(pairs, task, "global_1", "guide_full", "time")
        if global_time and global_time["n"]:
            lines.append(
                f"- {task} 等时间 global_1 相对 full guide 的 AUC 改善为 {number(global_time['mean'])}，"
                f"95% CI {interval(global_time)}，Holm p {number(global_time.get('holm_p'))}。"
            )
    return "\n".join(lines) or "等待完整配对块。"


def thresholds(rows):
    output = []
    for task in ("T1", "T2"):
        block = groups(rows, "confirm", task, "A")
        for method in ranking(block, task):
            complete = [r for r in block[method] if r["status"] == "COMPLETE"]
            if not complete:
                continue
            reached = [r for r in complete if r["target_reached"]]
            output.append(
                [
                    task,
                    method,
                    complete[0]["target"],
                    len(reached),
                    len(complete) - len(reached),
                    number(median(r["interactions_to_target"] for r in reached), 0)
                    if reached
                    else "—",
                    number(median(r["train_seconds_to_target"] for r in reached), 3)
                    if reached
                    else "—",
                ]
            )
    return table(
        [
            "任务",
            "方法",
            "阈值",
            "已到达",
            "右删失",
            "到达者交互中位数",
            "到达者训练秒中位数",
        ],
        output,
    )


def bc_cost():
    if not (OUT / "bc.json").exists():
        return "BC 校验尚未完成。"
    rows = [
        [
            family,
            info["steps"],
            number(info["wall_seconds"], 2),
            number(info["validation_loss"], 5),
        ]
        for family, info in load("bc.json").items()
    ]
    return table(["家族", "原 BC updates", "原 BC 训练秒", "验证 loss"], rows)


def mechanism_notes(records):
    by_case = {(r["task"], r["case"], int(r["K"]), r["method"]): r for r in records}
    parts = []
    for task, case in [("T1", "bc"), ("T2", "random")]:
        methods = [
            TERMINAL,
            "global_0.15",
            "global_1",
            "action_1",
            "guide_full",
            *E,
            *F,
            G,
        ]
        items = {m: by_case.get((task, case, 2, m)) for m in methods}
        if not all(items.values()):
            continue
        base = float(items[TERMINAL]["gradient_trace_cov"])
        guide = float(items["guide_full"]["guide_seconds"])
        parts.append(
            f"- {task} 的协方差迹相对 Terminal 变化为 "
            + "、".join(
                f"{m} 下降 {percent(1-float(items[m]['gradient_trace_cov'])/base)}"
                for m in ["global_0.15", "global_1", "guide_full", *E, *F, G]
            )
            + "。共享形状的 guide 构建时间相对 full guide 下降 "
            + "、".join(
                f"{m} {percent(1-float(items[m]['guide_seconds'])/guide)}" for m in E
            )
            + "。"
        )
    pool = (
        csv_rows("candidate_pool_diagnostics.csv")
        if (OUT / "candidate_pool_diagnostics.csv").exists()
        else []
    )
    pressure = next(
        (
            r
            for r in pool
            if r["dimension"] == "56" and r["coupling"] == "1.5" and r["M"] == "8"
        ),
        None,
    )
    if pressure:
        parts.append(
            f"- 56 维、耦合 1.5、M8 的解析压力设置中，F1 平均 anchor weight 为 {percent(pressure['anchor_weight'])}。"
        )
    return "\n".join(parts)


def fixed_time_context(rows, lock):
    if not lock:
        return "固定时间预算待冻结。"
    notes = []
    for task in ("T1", "T2"):
        same = groups(rows, "time", task, "A")
        if not same:
            continue
        base = same[TERMINAL]
        champ = lock["task_champions"][task]
        if champ not in same:
            continue
        theirs = same[champ]
        sampled = avg(theirs, "interactions")
        terminal_samples = avg(base, "interactions")
        if sampled is not None and terminal_samples is not None:
            notes.append(
                f"- {task} 在 {lock['time_budget_seconds'][task]} 秒内，Terminal 平均执行 "
                f"{number(terminal_samples,0)} 个计价交互，{champ} 平均执行 {number(sampled,0)} 个。"
            )
    return "\n".join(notes) or "实际等时间运行待完成。"


def execute(rows, pairs, decision, lock, timing):
    REPORT.mkdir(parents=True, exist_ok=True)
    complete = sum(r["status"] == "COMPLETE" for r in rows)
    attempted = len(rows)
    total = sum(r["training_seconds"] for r in rows)
    budget = load("budget.json")
    archived = len(list((OUT / "preprotocol_runs").glob("*.json")))
    mech = (
        csv_rows("component_screen.csv")
        if (OUT / "component_screen.csv").exists()
        else []
    )
    analytic = (
        csv_rows("nuisance_clipping.csv")
        if (OUT / "nuisance_clipping.csv").exists()
        else []
    )
    nuisance = next(
        (
            r
            for r in analytic
            if r["scenario"] == "nuisance_only"
            and r["method"] == TERMINAL
            and r["joint_kl"] == "0.1"
        ),
        {},
    )
    summary = f"完成 **{complete}/{attempted}** 个已尝试 run。累计训练 **{total/60:.2f} 分钟**。"
    if budget["actual_learning_wall_seconds"] is not None:
        summary += (
            f" 主流程计时 **{budget['actual_learning_wall_seconds']/60:.2f} 分钟**。"
        )
    summary += f" 早期协议审计保留 {archived} 条预备记录。协议状态为 **{decision['global_status']}**。"
    article(
        "RESULTS.md",
        [
            "# PSR CPU gate v2 结果",
            summary,
            "结果范围为 **official-code-adapted small-task comparison**。下表正向 paired AUC 表示候选改善。"
            "固定交互所有正式设置目标为 32768。Protocol A 的主比较保留论文采样器和专有训练设置。"
            "Protocol B 的归因比较采用共同 schedule 和 strict sampler。FPO 在 B 中仍保留专用 stochastic ODE。",
            "## 表 1 · 冻结策略机制",
            "T1 BC 策略使用 1,024 个配对 outer draws。梯度均值差、比率误差和有限 clip 梯度误差使用 48-state raw-prefix guide-MH 近似参考。",
            mechanism_table(mech, "T1", "bc"),
            "T2 使用独立随机 actor 与官方 GridWorld 回报。",
            mechanism_table(mech, "T2", "random"),
            "## 表 2 · T1 等交互比较",
            "### Protocol A",
            formal(rows, pairs, lock, "T1", "A"),
            "### Protocol B",
            formal(rows, pairs, lock, "T1", "B"),
            "### T1 预定义候选的配对差值",
            paired_table(pairs, "T1", lock),
            "## 表 3 · T2 等交互比较",
            "### Protocol A",
            formal(rows, pairs, lock, "T2", "A"),
            "### Protocol B",
            formal(rows, pairs, lock, "T2", "B"),
            "### T2 预定义候选的配对差值",
            paired_table(pairs, "T2", lock),
            "## 表 4 · 学习率日程对照",
            f"每个开发日程下展示最优 LR。全部 LR、种子与失败记录见 [schedule_comparison.csv]({RAW}schedule_comparison.csv)。",
            schedule_table(rows),
            "## 表 5 · 固定训练时间",
            "每个方法实际训练到预算后的首个完整 update。评估时间单列。末值取最终 checkpoint，AUC 接受截止点两侧观测值的插值。",
            "### T1",
            time_table(rows, "T1"),
            "### T2",
            time_table(rows, "T2"),
            "## 表 6 · 组合与消融",
            combo_table(),
            "## 表 7 · 研究主张",
            claims_table(decision),
            "## 目标阈值和 BC 成本",
            "阈值来自开发协议。到达时点使用实际固定评估网格，未在预算内到达的种子按右删失计。",
            thresholds(rows),
            "BC 费用来自初次训练检查点。v2 复用匹配数据哈希的确定权重。",
            bc_cost(),
            f"[模型容量]({RAW}model_capacity.csv) · [BC provenance]({RAW}bc.json)",
            "## 原始数据和图",
            f"[逐种子]({RAW}per_seed_results.csv) · [学习曲线]({RAW}learning_curves.csv) · "
            f"[配对结果]({RAW}paired_comparisons.json) · [固定时间曲线]({RAW}time_matched_curves.csv) · "
            f"[H/K]({RAW}hk_sensitivity.csv) · [失败及门控]({RAW}failed_and_skipped_runs.csv) · "
            f"[计时]({RAW}timing.json) · [冻结清单]({RAW}protocol_lock.json)",
            "\n".join(
                f"- [{path.stem}](figures/{path.name})"
                for path in sorted((REPORT / "figures").glob("*.png"))
            ),
        ],
    )
    article(
        "COMPONENT_ANALYSIS.md",
        [
            "# 组件分析",
            "## 冻结策略与边缘化对象",
            f"在 nuisance-only KL 0.1 的解析设置中，terminal 评分触发额外方向性 clipping 的比例为 "
            f"**{percent(nuisance.get('extra_clip'))}**。真实执行分布和 reward 在这个位移下固定。",
            "神经策略的真实行为变化用独立 CRN 动作样本的均值、协方差及一步更新回报测量。"
            "FPO CFM 只用于 proxy 诊断。raw-prefix 长链不提供 exact behavior KL。",
            f"[解析 nuisance 数据]({RAW}nuisance_clipping.csv) · [标量估计器和 CFM proxy]({RAW}nuisance_estimator_comparison.csv) · "
            f"[神经诊断]({RAW}neural_nuisance_clipping.csv)",
            mechanism_table(mech, "T1", "bc"),
            mechanism_notes(mech),
            "## 组件边界",
            "- E1 的共享 full covariance 通过共用与异质线性后验检查。E2 和 E3 用不同形状保持同一经 MH 校正的目标。"
            "E3 的稠密实现不自动获得低秩计算加速。\n"
            "- F1 的标量及高维比率检查通过。高维强耦合下的 anchor 权重集中构成适用性边界。"
            "每个外部样本的池大小与权重诊断单列。\n"
            "- G 的 T1 官方变换为 clip，T2 为 clip 后 round。两者保持早期 latent。Protocol B 的 M1 对照只替换最后评分。\n"
            "- K=H 时 E/F 的 raw suffix 样本退化到 anchor。G 的末步积分仍定义良好。D 走独立的 final-prefix 判定。",
            combo_table(),
            "## 数据",
            f"[Guide cost breakdown]({RAW}guide_cost_breakdown.csv) · [Pool diagnostics]({RAW}candidate_pool_diagnostics.csv) · "
            f"[Effect density]({RAW}effect_density_diagnostics.csv) · [Gaussian oracle]({RAW}oracle_headroom.csv) · [H/K]({RAW}hk_sensitivity.csv)",
        ],
    )
    notes = comparison_notes(pairs, lock)
    article(
        "RESEARCH_DECISION.md",
        [
            "# 研究决策",
            f"**{decision['decision']}**",
            notes,
            fixed_time_context(rows, lock),
            main_tradeoffs(pairs, lock),
            f"正式门槛为 T1 相对最强论文 baseline 至少 {percent(C['T1_practical_gain'])} 的 Regret-AUC 改善，"
            "同时胜过 terminal/global_1，并要求 T2 配对非劣和真实等时间证据。",
            claims_table(decision),
            "Novelty 状态为 **NOT_ESTABLISHED**，机器人 baseline 状态为 **NOT_TESTED**。"
            "解析反例确立了 nuisance clipping 的可能性。是否存在稳定且有实用价值的训练改善由正式种子判断。",
            f"[完整判断证据]({RAW}decision.json) · [统计表](RESULTS.md) · [近邻工作](NOVELTY_AUDIT.md)",
        ],
    )
    counts = Counter(r["stage"] for r in rows if r["status"] == "COMPLETE")
    article(
        "REVIEW_SUMMARY.md",
        [
            "# PSR CPU gate v2 审查摘要",
            summary,
            f"研究决策 **{decision['decision']}**。"
            f"各阶段完成数为 {', '.join(f'{name} {n}' for name,n in sorted(counts.items())) or '暂无'}。",
            notes,
            combo_table(),
            claims_table(decision),
            "## 复现和复核",
            "在子项目目录执行 `bash scripts/run_cpu_gate_v2.sh resume` 可继续锁定队列。"
            "执行 `bash scripts/run_cpu_gate_v2.sh report` 可从已保存的逐运行数据重建结果。",
            "[结果](RESULTS.md) · [组件分析](COMPONENT_ANALYSIS.md) · [研究决策](RESEARCH_DECISION.md) · "
            f"[Novelty audit](NOVELTY_AUDIT.md) · [运行清单]({RAW}manifest.json) · [完整原始结果]({RAW})",
        ],
    )
