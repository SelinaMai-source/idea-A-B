"""Rebuild every comparison, figure and recommendation from recorded seed results."""

import hashlib, io, json
from pathlib import Path
import yaml
from .core import paired, summarize, SEEDS
from .data import sha, digest

SOURCE = {
    "meld": "[MELD](https://github.com/declare-lab/MELD) 话轮文本",
    "full": "[ALFRED](https://github.com/askforalfred/alfred) 任务描述与受控交互",
}
THEORY = {
    "09": "锚定漂移界依赖正定性，混合熵发散命题不成立",
    "01": "单专家有累计覆盖恒等式，任意动态比较器存在下界",
    "04": "近端响应可微，截断误差可控，一般均衡收敛未证",
    "08": "原归因有反例，修正版仅在识别条件下估计条件均值",
    "05": "有限时域有误差递推，停时收敛还需要决策间隔",
    "10": "固定稳定项破坏不变性，归一化修正只处理统一缩放",
    "02": "正期望对数似然比足以保证一致，JS 本身不保证",
    "07": "互补问题反驳一般次模性，有限树可精确枚举",
    "03": "标准化残差影响有界，策略单调性未证",
    "06": "重置单臂可指数化，异质双预算的渐近最优性未证",
}


def read(p):
    return json.loads(p.read_text())


def fmt(s):
    return "—" if s is None else f"{s['mean']:.5f} ± {s['std']:.5f}"


def interval(d):
    return f"[{d['ci'][0]:+.5f}, {d['ci'][1]:+.5f}]"


def samples(d):
    return ", ".join(f"{s:+.6g}" for s in d["differences"])


def comparison(m, k):
    state = m["variants"][k]
    if state["test"] is not None:
        return "test", state["selected"], state["test"]
    val = state["validation"]
    if val:
        last = list(val)[-1]
        return "dev", last, val[last]
    return "dev", None, None


def conclusion(m, k):
    state = m["variants"][k]
    c = m["config"]
    if state["reason"] == "diagnosis":
        n = sum(x > 0 for x in m["diagnosis"]["differences"])
        return f"{c['diagnostic']} 仅有 {n} 个种子符合预期，无法确认失效，未运行方法和测试。"
    split, label, comp = comparison(m, k)
    weak = min(comp["paired"], key=lambda b: comp["paired"][b]["ci"][0])
    if not comp["safe"]:
        return f"{label} 在 {split} 未满足硬约束，不能据主指标判优。"
    if comp["passed"]:
        return f"{label} 在留出集通过全部门槛，最小区间下界对应 {weak}。"
    d = comp["paired"][weak]
    why = "存在持平或落后的种子" if min(d["differences"]) <= 0 else "三次同向但区间跨零"
    return f"{label} 在 {split} 对 {weak} {why}，配对区间 {interval(d)}。"


def plot(m):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    c = m["config"]
    metric = c["primary"]
    a = m["aggregates"]
    keys = [k for k in a if "/normal/" not in k]
    fig, ax = plt.subplots(figsize=(9.1, 2.2 + 0.37 * len(keys)), layout="constrained")
    for i, key in enumerate(keys):
        row = a[key][metric]
        label = key.split("/")[-1]
        color = (
            "#145475"
            if label in c["baselines"]
            else "#9c542b"
            if label.startswith("original")
            else "#087e71"
        )
        ax.errorbar(
            row["mean"], i, xerr=row["std"], fmt="o", capsize=4, color=color, lw=2, ms=6
        )
        x = [m["raw"][key + "/" + str(s)][metric] for s in SEEDS]
        ax.scatter(x, [i - 0.11, i, i + 0.11], color=color, s=11, alpha=0.55)
        if label in c["baselines"] and key.startswith("dev"):
            other = a["dev/normal/" + label][metric]
            ax.scatter(
                other["mean"],
                i,
                facecolors="none",
                edgecolors="#697784",
                marker="D",
                s=40,
            )
    ax.set_yticks(range(len(keys)), [key.replace("/hard/", "   ·   ") for key in keys])
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.24)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(
        c["id"] + "   /   " + metric + ("   ↑" if c["sign"] == 1 else "   ↓"),
        loc="left",
        fontweight="bold",
        pad=18,
    )
    ax.set_xlabel(
        "Hard stream   ·   mean ± sample SD    /    small points = seeds    /    ◇ = matched normal mean"
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return buf.getvalue()


def constraint(c, comp):
    if c["id"][:2] not in ("04", "10"):
        return "无额外硬约束"
    return "满足约束" if comp["safe"] else "未满足约束"


def interpretation(m):
    c = m["config"]
    key = c["id"][:2]
    a = m["aggregates"]
    if not m["confirmed"]:
        return f"预设诊断要求每个种子同时支持 {c['measure']} 的预期变化。当前流未提供这种证据。应先检查信号强度和正常条件的基线表现，不能从早停推断方法有效或无效。"
    limits = {
        "09": "遮词改变语义信息，未单独操纵偶然噪声。门控与时序平滑还会跨不同说话人共享证据，可能抹平真实类别切换。下一轮应按说话人分层并引入多标注者。",
        "01": "固定校准失准只支持引入在线更新。比较固定步长 ACI 与多专家方法时还需考虑澄清率和集合大小。变点混合会把权重拉向均匀分布，无法直接保证快速专家占优。",
        "04": "福利与漂移界分别判定。对照策略仅优化短期收益或静态伙伴目标，受控代理的响应又与隐式梯度模型同构。下一步应当使用不同的伙伴更新规则和统一受约束基线。",
        "08": "关键权限状态与未确认动作的组合几乎直接标识注入事件。残差项还会把末端负反馈重复分配到其他时间步。需要多处相似但无因果作用的干扰事件与独立回放验证。",
        "05": "观测中的风险通道直接反映持续困难，单步分类器可以利用这一分离。应引入部分重叠的观测分布，检查等待的条件价值。",
        "10": "成员效用平衡、最小增益与几何均值排序可以不同。部署投影直接保证已知概率上限。仍需逐项分离频率变化、评分缩放和投影的贡献。",
        "02": "类别冲突由替换指令产生，实际行为描述更接近生成标签。该构造只测试冲突重加权，无法证明模型识破策略性伪报。",
        "07": "环境向预算感知方法提供准确摩擦成本。对照采用均匀成本或熵准则，无法据此区分显式预算筛选和信息价值排序各自的因果作用。",
        "03": "真实罕见事故与错误负反馈都会产生大残差。尾部目标和门控可能相互抵消，应在有可信事件标记的独立数据上复核。",
        "06": "核实会改变后续信念。基线未主动核实，故召回率差异混合了调度与信息获取效应。应增加相同核实频率的对照。",
    }
    rows = []
    for variant in m["variants"]:
        main = a["dev/hard/" + variant + "_v0"][c["primary"]]
        ablated = a["dev/hard/" + variant + "_ablation"][c["primary"]]
        rows.append(
            f"{variant} 初始完整方法为 {fmt(main)}，{c['ablation']}后为 {fmt(ablated)}。"
        )
    return " ".join(rows) + " " + limits[key]


def documents(m):
    c = m["config"]
    change = m["diagnosis"]
    a = m["aggregates"]
    intro = [
        f"# {c['id']} 单卡验证",
        c["hypothesis"],
        f"证据等级 **{c['grade']}**。输入来自 {SOURCE[c['kinds'][0]]}。冻结 Qwen2.5-VL-7B-Instruct，文本通道，NF4 与 BF16。训练、验证、留出输入数量依次为 {', '.join(str(m['counts'][k]) for k in ('train', 'dev', 'test'))}。数量表示基础语料范围，评估程序只在锁定后对入选配置计算留出指标。",
        c["correction"],
        f"主指标为 {c['primary']}，{'越高' if c['sign'] > 0 else '越低'}越好。原式 **{m['variants']['original']['status']}**，修正版 **{m['variants']['corrected']['status']}**。",
        "## 失效诊断",
        f"预设比较对象为 {c['diagnostic']}，诊断指标为 {c['measure']}。按种子 {c['seeds']} 排列，正数表示预期退化。配对差为 {samples(change)}，汇总为 {fmt(change)}，95% 区间为 {interval(change)}。{'三次均复现。' if m['confirmed'] else '未一致复现。'}",
        "![逐种子主指标](results/plot.png)",
        "## 同条件对照",
    ]
    metrics = list(
        dict.fromkeys([c["primary"], *[k for row in a.values() for k in row]])
    )
    header = "| 划分与方法 | " + " | ".join(metrics) + " |"
    rows = [header, "|" + "---|" * (1 + len(metrics))]
    for key, row in a.items():
        rows.append(
            "| " + key + " | " + " | ".join(fmt(row.get(x)) for x in metrics) + " |"
        )
    intro.append("\n".join(rows))
    log = [
        "# 验证集优化记录",
        f"所有轮次共享训练集、种子及对照方法。消融操作为“{c['ablation']}”，使用各自初始配置。",
    ]
    for variant, state in m["variants"].items():
        lines = [f"## {variant} · {state['status']}", conclusion(m, variant)]
        log.append("## " + variant)
        if not state["validation"]:
            log.append("诊断门未通过，未启动优化。")
        groups = [("dev", k, v) for k, v in state["validation"].items()]
        if state["test"]:
            groups.append(("test", state["selected"], state["test"]))
        if groups:
            table = [
                "| 阶段 | 版本 | 基线 | 逐种子差值 | 差值均值 ± 标准差 | 95% 配对区间 | 约束 |",
                "|---|---|---|---|---|---|---|",
            ]
            for split, label, comp in groups:
                for b, delta in comp["paired"].items():
                    table.append(
                        f"| {split} | {label} | {b} | {samples(delta)} | {fmt(delta)} | {interval(delta)} | {constraint(c, comp)} |"
                    )
            lines.append("\n".join(table))
        for i, (label, comp) in enumerate(state["validation"].items()):
            if i:
                prev = state["validation"][variant + "_v" + str(i - 1)]
                b = min(prev["paired"], key=lambda x: prev["paired"][x]["ci"][0])
                change = c["variants"][variant].get("adjustments", c["adjustments"])[
                    i - 1
                ]
                log.append(
                    f"OPTIMIZE v{i}。上轮对 {b} 的区间为 {interval(prev['paired'][b])}，{constraint(c, prev)}。{change}。"
                )
            log.append(
                label
                + " 的验证集主指标为 "
                + fmt(a["dev/hard/" + label][c["primary"]])
                + ("，入选。" if comp["passed"] else "，未通过。")
            )
        log.append(conclusion(m, variant))
        intro.extend(lines)
    intro.extend(
        [
            "## 机制审计",
            interpretation(m),
            "## 解释范围",
            "正配对差表示改进。未运行的结果缺失，不能按零计。三个种子共享语料，区间仅反映本协议下的种子变化，未校正多重比较，验证阶段还存在选择偏差。PASS (SOTA) 只描述本项目的比较门槛。基线均为工程适配，未使用论文原始模型检查点。",
            "[逐轮优化](results/optimization_log.md) · [定义与适用范围](README.md) · [理论审计](THEORY.md) · [逐种子记录](results/seeds.json)",
        ]
    )
    audit_text = [
        "# " + c["id"] + " 运行审计",
        "输入签名为 `"
        + m["fingerprint"]
        + "`。配置、数据、代码和冻结输出摘要见 [运行清单](results/run_manifest.json)。",
        f"证据级别为 {c['grade']}，{len(c['baselines'])} 个工程基线，共 {len(m['raw'])} 条逐种子记录。正常和困难条件共享任务划分及种子。三次同向退化条件"
        + ("成立。" if m["confirmed"] else "未成立。"),
        "## 决策记录",
    ]
    for variant, state in m["variants"].items():
        audit_text.append(
            f"**{variant}** · {state['status']} · 优化 {state['rounds']} 轮 · 留出配置 {state['selected'] or '缺失'}。"
            + conclusion(m, variant)
        )
    audit_text += [
        "## 复核路径",
        "从 [种子日志](results/seeds.json) 逐组重算均值和样本标准差。按 [配置锁](results/lock.json) 筛选留出记录并复核同种子差值、双侧区间、硬约束与状态。所有缺失比较均不参与排序。",
        "[机制分析与全表](REPORT.md) · [数学条件](THEORY.md) · [基线实现范围](README.md)",
    ]
    return {
        "AUDIT.md": "\n\n".join(audit_text) + "\n",
        "REPORT.md": "\n\n".join(intro) + "\n",
        "results/optimization_log.md": "\n\n".join(log) + "\n",
    }


def render(folder):
    m = read(folder / "results/metrics.json")
    for path, contents in documents(m).items():
        (folder / path).write_text(contents)
    (folder / "results/plot.png").write_bytes(plot(m))


def audit(folder):
    out = folder / "results"
    m = read(out / "metrics.json")
    meta = read(out / "run_manifest.json")
    records = read(out / "seeds.json")
    lock = read(out / "lock.json")
    assert (
        meta["status"] == "complete"
        and meta["metrics_sha256"] == sha(out / "metrics.json")
        and meta["seeds_sha256"] == sha(out / "seeds.json")
    )
    assert (
        m["fingerprint"]
        == meta["fingerprint"]
        == records["fingerprint"]
        == lock["fingerprint"]
    )
    assert records["runs"] == m["raw"]
    assert digest([meta["cache"], meta["source"]]) == m["fingerprint"]
    assert set(meta["cache"]) == set(m["config"]["kinds"])
    assert meta["direction"] == folder.name == m["config"]["id"]
    assert m["counts"] == meta["counts"]
    assert all(
        (folder / file).is_file()
        for file in [
            "README.md",
            "THEORY.md",
            "run_exp.py",
            "method.py",
            "baseline.py",
            "env_data.py",
        ]
    )
    assert any((folder / "tests").glob("test_*.py"))
    assert all(sha(p) == h for p, h in meta["source"].items())
    c = m["config"]
    assert c == yaml.safe_load((folder / "config.yaml").read_text())
    assert set(m["raw"]) == {f"{k}/{s}" for k in m["aggregates"] for s in SEEDS}
    for key, agg in m["aggregates"].items():
        assert summarize([m["raw"][f"{key}/{s}"] for s in SEEDS]) == agg

    def values(split, name):
        return [m["raw"][f"{split}/hard/{name}/{s}"][c["primary"]] for s in SEEDS]

    def diagnosis(condition):
        rows = []
        for seed in SEEDS:
            key = f"dev/{condition}/"
            val = m["raw"][key + c["diagnostic"] + "/" + str(seed)][c["measure"]]
            if c["id"] == "09_DE_TTA":
                val -= m["raw"][key + "Source-Only/" + str(seed)][c["measure"]]
            rows.append(val)
        return rows

    assert (
        paired(diagnosis("hard"), diagnosis("normal"), c["adverse"]) == m["diagnosis"]
    )
    assert all(d > 0 for d in m["diagnosis"]["differences"]) == m["confirmed"]
    assert meta["free_MiB"][1] >= meta["free_MiB"][0] - 1024
    for b in c["baselines"]:
        for condition in ["normal", "hard"]:
            assert f"dev/{condition}/{b}" in m["aggregates"]
    for k, v in m["variants"].items():
        assert v["selected"] == lock["selection"][k] and v["rounds"] <= 2
        assert bool(v["test"]) == bool(v["selected"])
        assert bool(v["validation"]) == m["confirmed"]
        assert (f"dev/hard/{k}_ablation" in m["aggregates"]) == m["confirmed"]
        assert not any(
            key.startswith("test/hard/" + k + "_")
            and key != "test/hard/" + str(v["selected"])
            for key in m["aggregates"]
        )
        if v["validation"]:
            assert len(v["validation"]) == v["rounds"] + 1
            assert [n for n, x in v["validation"].items() if x["passed"]] == (
                [v["selected"]] if v["selected"] else []
            )
            assert v["selected"] or v["rounds"] == 2
        for split, label, comp in [
            ("dev", n, x) for n, x in v["validation"].items()
        ] + ([("test", v["selected"], v["test"])] if v["test"] else []):
            assert set(comp["paired"]) == set(c["baselines"])
            for b, delta in comp["paired"].items():
                assert (
                    paired(values(split, label), values(split, b), c["sign"]) == delta
                )
            rows = [m["raw"][f"{split}/hard/{label}/{seed}"] for seed in SEEDS]
            assert comp["safe"] == all(
                row.get("zero_violation", 1) >= 1
                and row.get("constraint_violation", 0) <= 1e-8
                for row in rows
            )
            assert comp["passed"] == (
                comp["safe"] and all(d["wins"] for d in comp["paired"].values())
            )
        assert (v["status"] == "PASS (SOTA)") == bool(v["test"] and v["test"]["passed"])
    for path, contents in documents(m).items():
        assert (folder / path).read_text() == contents
    assert sha(out / "plot.png") == hashlib.sha256(plot(m)).hexdigest()
    print(folder, "audit OK", len(m["raw"]), "seed records", flush=True)


def summary(order, check=False):
    table = [
        "| 方向 | 证据 | 原式 / 修正版 | 主指标 | 最强基线 | 原式 | 修正版 | 优化轮次 | 理论范围 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    details = []
    rank = []
    for name in order:
        m = read(Path(name) / "results/metrics.json")
        c = m["config"]
        a = m["aggregates"]
        primary = c["primary"]
        states = m["variants"]

        def best(split):
            return max(
                c["baselines"],
                key=lambda b: c["sign"] * a[split + "/hard/" + b][primary]["mean"],
            )

        def cell(k):
            split, label, _ = comparison(m, k)
            return (
                "—"
                if not label
                else f"{split} {label} {fmt(a[split + '/hard/' + label][primary])}"
            )

        split, label, comp = comparison(m, "original")
        baseline = best(split)
        bstat = a[split + "/hard/" + baseline][primary]
        table.append(
            f"| [{name}]({name}/REPORT.md) | {c['grade']} | "
            + " / ".join(v["status"] for v in states.values())
            + f" | {primary} | {split} {baseline} {fmt(bstat)} | {cell('original')} | {cell('corrected')} | "
            + " / ".join(str(v["rounds"]) for v in states.values())
            + f" | {THEORY[name[:2]]} |"
        )
        details.append("### " + name)
        details.append(
            f"失效诊断 {c['diagnostic']} · {c['measure']} · {fmt(m['diagnosis'])} · {interval(m['diagnosis'])}"
        )
        for k in states:
            sp, version, comparison_data = comparison(m, k)
            details.append(k + " · " + conclusion(m, k))
            if comparison_data:
                details.append(
                    sp
                    + " · "
                    + version
                    + " · "
                    + " · ".join(
                        f"{b} {fmt(a[sp + '/hard/' + b][primary])}，差值区间 {interval(delta)}"
                        for b, delta in comparison_data["paired"].items()
                    )
                )
        candidate = "original"
        if (
            states["original"]["status"] != "PASS (SOTA)"
            and states["corrected"]["status"] == "PASS (SOTA)"
        ):
            candidate = "corrected"
            split, label, comp = comparison(m, candidate)
            baseline = best(split)
            bstat = a[split + "/hard/" + baseline][primary]
        if comp:
            delta = comp["paired"][baseline]
            relative = delta["mean"] / max(0.01, abs(bstat["mean"]))
            # Rank by evidence first, then uncertainty-adjusted relative improvement.
            lower = min(d["ci"][0] for d in comp["paired"].values()) / max(
                0.01, abs(bstat["mean"])
            )
            theory = name[:2] in ("01", "05", "10", "02", "06")
            rank.append(
                (
                    (
                        states[candidate]["status"] == "PASS (SOTA)",
                        comp["safe"],
                        lower > 0,
                        c["grade"] == "B",
                        theory,
                        lower,
                        relative,
                    ),
                    name,
                    f"{label} 在 {split} 对 {baseline} 的配对差为 {fmt(delta)}，区间 {interval(delta)}。{THEORY[name[:2]]}。",
                )
            )
    content = [
        "# 具身交互单卡验证汇总",
        "按执行顺序列示。原式与修正版独立判定。dev 表示诊断或最后一轮验证，test 表示锁定后的留出评估。表中基线按原式所在划分选择，修正版的同划分比较见下文。缺失表示按协议未运行。",
        "\n".join(table),
        "## 后续扩展优先级",
        "扩展建议先看原式，仅在原式未通过且修正版通过留出评估时单列修正版。优先考虑通过留出评估、满足约束、各配对区间下界为正的方案，再考虑证据等级、直接适用的理论保证、相对改进的区间下界和均值。未通过的入选项只建议补证，不能据此主张领先。",
    ]
    for j, (criteria, name, reason) in enumerate(sorted(rank, reverse=True)[:3], 1):
        content.append(
            f"{j}. **{name}** · "
            + ("已通过项目比较。" if criteria[0] else "证据不足。")
            + reason
        )
    content += [
        "## 证据边界与补证顺序",
        "CS-BToM 应增加真实视频和独立拒绝标注，检查冲突识别与协作接受率之间的取舍。WHI-MEM 应与同等核实次数的策略比较。BASC 仅修正版入选，应在不同伙伴动力学和受约束的种群策略下重测。AW-EVOI 的成本由模拟器准确提供，需用未知成本和真实退出数据补证。其他未通过方向不做领先判断，NG-CVaR-SI 甚至未通过失效诊断。",
        "## 逐方向判定和配对区间",
        *details,
        "## 范围",
        "验证使用 MELD 文本及 ALFRED 轨迹注释。B 级使用受控输入变化，C 级使用真实模型输出驱动数学环境。没有官方仿真榜单成绩。三个种子无法刻画跨任务、跨人群和模型版本的变异。每组区间基于配对样本标准差和自由度为二的双侧 t 分位数。详见 [复现说明](EMBODIED.md)。",
    ]
    path = Path("SUMMARY_REPORT_v0.md")
    text = "\n\n".join(content) + "\n"
    if check:
        assert path.read_text() == text
    else:
        path.write_text(text)
