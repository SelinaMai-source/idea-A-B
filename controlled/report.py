"""Rebuild all controlled tables from paired observations and verify persisted artifacts."""

from .protocol import *
from PIL import Image
import shutil


def fmt(x):
    return "未定义" if x is None else (f"{x:.3g}" if 0 < abs(x) < 0.001 else f"{x:.4f}")


def est(s):
    return fmt(s["mean"]) + " ± " + fmt(s["std"])


def ci(s):
    return "[" + ", ".join(map(fmt, s["ci95"])) + "]"


def write(p, txt):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(txt.rstrip() + "\n")
    tmp.replace(p)


def build(k, m, lock, dev, test):
    config = lock["design"]
    check(
        config["direction"] == k
        and config["method"] == m.NAME
        and config["metric"] == m.METRIC,
        "incorrect direction or metric",
    )
    check(
        config["baselines"] == m.BASELINES
        and config["ablations"] == m.ABLATIONS
        and config["seeds"] == list(SEEDS),
        "changed protocol",
    )
    metrics = dict(
        stage="controlled",
        status="MEASURED",
        direction=FOLDERS[k],
        lock=lock,
        lock_digest=digest(lock),
        seeds=list(SEEDS),
        baselines=m.BASELINES,
    )
    ablation = dict(lock_digest=digest(lock), planned=m.ABLATIONS)
    stress = dict(
        lock_digest=digest(lock), planned=list(next(iter(dev.values()))["conditions"])
    )
    for split, runs in [("dev", dev), ("test", test)]:
        for r in runs.values():
            verify_seed(k, m, r)
            check(list(r["conditions"]) == stress["planned"], "condition grid mismatch")
            check(
                r["primary_conditions"] == dev[str(SEEDS[0])]["primary_conditions"],
                "primary grid changed",
            )
        metrics[split] = part = collect(runs, m)
        ablation[split] = dict(
            statistics={x: part["statistics"][x] for x in [m.NAME, *m.ABLATIONS]},
            paired={x: part["paired"][x] for x in m.ABLATIONS},
        )
        stress[split] = {}
        for c in stress["planned"]:
            raw = {s: r["conditions"][c] for s, r in runs.items()}
            stress[split][c] = dict(
                raw=raw, statistics=aggregate(raw), paired=paired(raw, m)
            )
    check(
        lock["dev_digest"] == digest(metrics["dev"])
        and selection(config, metrics["dev"]) == lock["selected"],
        "dev selection drift",
    )
    metrics["paired"] = metrics["test"]["paired"][lock["selected"]]
    return metrics, ablation, stress


def render(k, m, d, a, stress):
    best = d["lock"]["selected"]
    test = d["test"]
    stats = test["statistics"]
    pair = d["paired"]
    metric = m.METRIC
    conditions = test["samples"]["42"]["primary_conditions"]
    primary = (
        "、".join(conditions)
        if len(conditions) < 10
        else f"全部 {len(conditions)} 个条件"
    )
    title = FOLDERS[k]
    lines = [
        f"# {title} · 同骨干受控比较",
        "",
        f"在锁定测试集上，{m.NAME} 的 {metric} 为 **{est(stats[m.NAME][metric])}**。开发集选定的 {best} 为 {est(stats[best][metric])}。配对差值 {fmt(pair['delta'])}，95% 区间 {ci(pair)}，Holm 校正 p 为 {fmt(pair['holm'])}。",
        "",
        "## 实验边界",
        "",
        m.INFO,
        "",
        m.BUDGET,
        "",
        f"主指标等权汇总以下条件中的种子内均值。{primary}。五个种子依次为 42、123、2026、777、999。方法之间共用同一批输入与环境随机量。给定开发集选择后才解锁测试，报告种子间样本标准差和双侧配对 t 区间。校正族为同一条件下完整方法相对所有预先声明基线和消融的比较，未跨压力条件校正。方差为零时不报告显著性。固定数据的种子变异不能代表新数据集的不确定性。",
        "",
        "## 主比较与组件消融",
        "",
        f"| 方法 | 开发集 {metric} | 测试集 {metric} | 完整方法减该项 | 95% 配对区间 | p | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in [m.NAME, *m.BASELINES, *m.ABLATIONS]:
        row = test["paired"].get(name)
        fields = (
            [fmt(row["delta"]), ci(row), fmt(row["p"]), fmt(row["holm"])]
            if row
            else ["—"] * 4
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    est(d["dev"]["statistics"][name][metric]),
                    est(stats[name][metric]),
                    *fields,
                ]
            )
            + " |"
        )
    lost = [x for x in m.ABLATIONS if test["paired"][x]["delta"] < 0]
    lines += [
        "",
        (
            "均值高于完整方法的消融有 " + "、".join(lost) + "。"
            if lost
            else "本次消融中没有均值高于完整方法的配置。"
        )
        + "差值的符号不能单独证明因果机制。",
        "",
        "## 压力条件",
        "",
        f"| 条件 | {m.NAME} | {best} | 配对差值 |",
        "|---|---:|---:|---:|",
    ]
    for c, row in stress["test"].items():
        s = row["statistics"]
        lines.append(
            f"| {c} | {est(s[m.NAME][metric])} | {est(s[best][metric])} | {fmt(row['paired'][best]['delta'])} |"
        )
    names = [m.NAME, *m.BASELINES]
    extra = [x for x in stats[m.NAME] if x not in [metric, "interactions"]]
    lines += [
        "",
        "## 辅助指标",
        "",
        "| 方法 | " + " | ".join(extra) + " |",
        "|---|" + "---:|" * len(extra),
    ]
    for x in names:
        lines += ["| " + x + " | " + " | ".join(est(stats[x][v]) for v in extra) + " |"]
    diag = [r["diagnostics"] for r in test["samples"].values()]
    if k == "08":
        lines += [
            "",
            "### 双稳健性",
            "",
            "| 指定正确的模型 | 平均偏差 | 平均绝对误差 |",
            "|---|---:|---:|",
        ]
        for case in m.CASES:
            lines.append(
                "| "
                + case
                + " | "
                + " | ".join(
                    est(estimate([r["aipw"][case][x] for r in diag]))
                    for x in ["bias", "mae"]
                )
                + " |"
            )
    if k == "06":
        lines += [
            "",
            "v0 将主动刷新和上下文选择混合计分，且衰减、正则与指数近似会同时影响排序。本轮先分开探测日程与打包，再逐项替换。零探测展示纯打包能力。对不可入选的证据，即使放宽容量也无法补回。",
            "",
            "| 每步探测 | 完整方法 | "
            + " | ".join("Δ " + x for x in m.ABLATIONS)
            + " |",
            "|---|---:|" + "---:|" * len(m.ABLATIONS),
        ]
        for p in ["0", "0.2", "0.5", "1"]:
            group = [
                r for c, r in stress["test"].items() if c.startswith("P=" + p + "/")
            ]
            check(len(group) == 4, "unmatched capacity")
            lines += [
                "| "
                + p
                + " | "
                + fmt(rate([r["statistics"][m.NAME][metric]["mean"] for r in group]))
                + " | "
                + " | ".join(
                    fmt(rate([r["paired"][x]["delta"] for r in group]))
                    for x in m.ABLATIONS
                )
                + " |"
            ]
    if k == "04":
        lines += [
            "",
            "### 响应近似与对偶步长",
            "",
            "| 参数 | 团队收益 | 超额负担 | 导数误差 |",
            "|---|---:|---:|---:|",
        ]
        for x in sorted(set(stats) - set(names + m.ABLATIONS)):
            lines += [
                "| "
                + x
                + " | "
                + " | ".join(
                    est(stats[x][v])
                    for v in ["return", "violation", "truncation_error"]
                )
                + " |"
            ]
    if k == "09":
        z = test["paired"]["Source-Only"]
        verdict = "高于" if z["delta"] > 0 else "低于" if z["delta"] < 0 else "等于"
        lines += [
            "",
            f"DE-TTA 的准确率均值{verdict} Source-Only，差值 {fmt(z['delta'])}，区间 {ci(z)}，校正 p 为 {fmt(z['holm'])}。{diag[0]['matched']} 条测试台词能够唯一对齐五票。人类投票熵均值 {fmt(diag[0]['human_entropy'])} nat，预测熵与之相关系数 {fmt(diag[0]['entropy_corr'])}。见 [EmotionX](https://github.com/bshmueli/EmotionX-2019) 和 [MELD](https://github.com/declare-lab/MELD)。",
        ]
    if k == "01":
        lines += [
            "",
            "### 覆盖与效率",
            "",
            "| 四段突变 | 方法 | 覆盖率最差的段 | 平均集合大小 | 非支配点 |",
            "|---|---|---:|---:|---|",
        ]
        points = [
            (
                c,
                x,
                r["statistics"][x]["worst_coverage"]["mean"],
                r["statistics"][x]["size"]["mean"],
            )
            for c, r in stress["test"].items()
            if c.startswith("blocks=4")
            for x in names
        ]
        for c, x, y, z in points:
            efficient = not any(
                yy >= y and zz <= z and (yy > y or zz < z) for _, _, yy, zz in points
            )
            lines += [
                f"| {c} | {x} | {fmt(y)} | {fmt(z)} | {'是' if efficient else '否'} |"
            ]
    lines += [
        "",
        "## 理论与限制",
        "",
        m.THEORY,
        "",
        "本表是共用任务上的迁移评测。原作者实现与历史表格的对照保存在[复现附录](../REPRODUCTION_REPORT.md)。所有条件和种子明细见[主结果](results/metrics_v1.json)、[消融](results/ablations_v1.json)和[压力测试](results/stress_test_v1.json)。",
        "",
        "![主比较](results/plot_main_v1.png)",
        "",
        "![消融](results/plot_ablation_v1.png)",
        "",
        "![压力与效率](results/plot_stress_or_pareto_v1.png)",
    ]
    return "\n".join(lines) + "\n"


def optimization(k, m, d):
    return (
        "\n".join(
            [
                f"# {FOLDERS[k]} · 配置记录",
                "",
                m.BUDGET,
                "",
                "采用代码预设超参数。开发集仅选公平基线，未按测试表现重选方法。",
                f"锁定时间为 {d['lock']['locked_at']}。选择 {d['lock']['selected']}。",
                f"锁文件摘要为 {d['lock_digest']}。",
                "",
                "逐种子原始值、输入与代码哈希、数据划分及辅助统计见本目录的 JSON。保留负结果及重复值，未因性能剔除种子。",
                "",
                m.THEORY,
            ]
        )
        + "\n"
    )


PLOTS = ["plot_main_v1.png", "plot_ablation_v1.png", "plot_stress_or_pareto_v1.png"]


def plot(k, m, d, stress, dest):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#253b49",
            "text.color": "#253b49",
            "axes.edgecolor": "#bbccd5",
            "xtick.color": "#344d5b",
            "ytick.color": "#344d5b",
        }
    )
    teal, blue, orange = "#007970", "#35629a", "#bc5918"
    best = d["lock"]["selected"]

    def finish(fig, ax, i, title):
        ax.set_title(
            FOLDERS[k] + "   /   " + title, loc="left", fontweight="bold", pad=16
        )
        ax.grid(axis="x" if i < 2 else "y", alpha=0.22)
        ax.set_axisbelow(True)
        fig.tight_layout(pad=1.5)
        fig.savefig(
            dest / PLOTS[i],
            dpi=300,
            facecolor="white",
            metadata={"Description": d["lock_digest"]},
        )
        plt.close(fig)

    for i, names in enumerate([[m.NAME, *m.BASELINES], m.ABLATIONS]):
        fig, ax = plt.subplots(figsize=(8.0, 2.2 + 0.48 * len(names)))
        for j, x in enumerate(names):
            color = teal if x == m.NAME else orange if x == best or i else blue
            if i:
                s = d["test"]["paired"][x]
                value = s["delta"]
                err = s["ci95"][1] - value
            else:
                s = d["test"]["statistics"][x][m.METRIC]
                value = s["mean"]
                err = s["std"]
            ax.errorbar(value, j, xerr=err, fmt="o", color=color, lw=2, capsize=4, ms=7)
        if i:
            ax.axvline(0, c="#8497a3", ls="--", lw=1)
        ax.set_yticks(np.arange(len(names)), names)
        ax.invert_yaxis()
        ax.set_xlabel(
            "Full minus ablation  /  95% paired CI"
            if i
            else m.METRIC + "  /  mean ± sample SD"
        )
        ax.margins(y=0.16, x=0.15)
        finish(fig, ax, i, "Component effects" if i else "Locked test   ·   5 seeds")
    names = [m.NAME, *m.BASELINES] if k in ["01", "02", "06"] else [m.NAME, best]
    cases = stress["test"]
    fig, ax = plt.subplots(
        figsize=(
            max(8, 0.43 * len(cases)) if k not in ["02", "01"] else 8,
            5.2 if len(cases) < 12 or k == "02" else 6.3,
        )
    )
    frontier_points = []
    for j, x in enumerate(names):
        if k in ("01", "02"):
            sub = [
                z["statistics"][x]
                for c, z in cases.items()
                if k != "01" or c.startswith("blocks=4/")
            ]
            a, b = (
                ("size", "worst_coverage")
                if k == "01"
                else ("rejection", "reference_welfare")
            )
            xx = [r[a]["mean"] for r in sub]
            yy = [r[b]["mean"] for r in sub]
            if k == "02":
                # Compare the same equally weighted four-regime mixture at each policy cost.
                xx = [
                    rate(
                        [
                            z["statistics"][x][a]["mean"]
                            for c, z in cases.items()
                            if c.endswith("/cost=" + cost)
                        ]
                    )
                    for cost in ["0.1", "0.5", "1", "2", "5"]
                ]
                yy = [
                    rate(
                        [
                            z["statistics"][x][b]["mean"]
                            for c, z in cases.items()
                            if c.endswith("/cost=" + cost)
                        ]
                    )
                    for cost in ["0.1", "0.5", "1", "2", "5"]
                ]
            frontier_points.extend(zip(xx, yy))
            ax.set_xlabel("Mean set size" if k == "01" else "Rejection rate")
            ax.set_ylabel(
                "Worst regime coverage" if k == "01" else "Welfare at fixed unit cost"
            )
            ax.scatter(
                xx, yy, s=38, label=x, marker=["o", "s", "D", "^"][j], alpha=0.78
            )
        else:
            yy = [r["statistics"][x][m.METRIC]["mean"] for r in cases.values()]
            ax.plot(range(len(cases)), yy, marker="o", ms=4, lw=1.6, label=x)
            ax.set_xticks(
                range(len(cases)),
                list(cases),
                rotation=55 if len(cases) >= 4 else 0,
                ha="right" if len(cases) >= 4 else "center",
                fontsize=8,
            )
            ax.set_ylabel(m.METRIC)
    if frontier_points:
        boundary = []
        for left, height in sorted(set(frontier_points), key=lambda z: (z[0], -z[1])):
            if not boundary or boundary[-1][1] < height:
                boundary.append((left, height))
        ax.plot(
            *zip(*boundary),
            color="#243a52",
            marker="o",
            ms=10,
            mfc="none",
            lw=1,
            ls="--",
            label="Non-dominated",
        )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncol=min(3, len(names)),
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        FOLDERS[k]
        + "   /   "
        + ("Efficiency frontier" if k == "01" else "Stress conditions"),
        x=0.115,
        y=0.99,
        ha="left",
        fontweight="bold",
    )
    finish(fig, ax, 2, "")


def paths(k):
    folder = ROOT / FOLDERS[k]
    r = folder / "results"
    return (
        folder,
        r,
        [r / (name + "_v1.json") for name in ["metrics", "ablations", "stress_test"]],
    )


def publish(k, m, lock, dev, test):
    folder, r, files = paths(k)
    d, a, s = build(k, m, lock, dev, test)
    r.mkdir(parents=True, exist_ok=True)
    for p, obj in zip(files, [d, a, s]):
        save(p, obj)
    save(folder / "config_v1.json", lock["design"])
    save(r / "test_lock_v1.json", lock)
    plot(k, m, d, s, r)
    if not (folder / "REPORT_v0.md").exists():
        shutil.copyfile(folder / "REPORT.md", folder / "REPORT_v0.md")
    for name in ["REPORT.md", "REPORT_v1.md"]:
        write(folder / name, render(k, m, d, a, s))
    write(r / "optimization_log_v1.md", optimization(k, m, d))
    write(folder / "THEORY_v1.md", f"# {FOLDERS[k]}\n\n" + m.THEORY)
    save(
        r / "controlled_manifest.json",
        {p.name: sha(p) for p in [*files, *(r / x for x in PLOTS)]},
    )
    verify(k)
    summary_files(True)


def verify(k):
    m = module(k)
    folder, r, files = paths(k)
    d, a, s = map(load, files)
    manifest = load(r / "controlled_manifest.json")
    for p in [*files, *(r / x for x in PLOTS)]:
        check(sha(p) == manifest[p.name], "artifact digest drift " + p.name)
        if p.suffix == ".png":
            with Image.open(p) as im:
                check(
                    all(abs(x - 300) < 0.02 for x in im.info["dpi"])
                    and im.info["Description"] == d["lock_digest"],
                    "plot provenance or resolution",
                )
                im.verify()
    runs = []
    for split in ["dev", "test"]:
        part = d[split]
        runs.append(
            {
                seed: dict(
                    **part["samples"][seed],
                    main=v,
                    conditions={c: row["raw"][seed] for c, row in s[split].items()},
                )
                for seed, v in part["raw"].items()
            }
        )
    lock = load(r / "test_lock_v1.json")
    check(load(folder / "config_v1.json") == lock["design"], "protocol mismatch")
    check(build(k, m, lock, *runs) == (d, a, s), "statistics mismatch")
    check(
        (r / "optimization_log_v1.md").read_text() == optimization(k, m, d),
        "optimization log mismatch",
    )
    for name in ["REPORT.md", "REPORT_v1.md"]:
        check(
            (folder / name).read_text() == render(k, m, d, a, s), "report mismatch " + k
        )
    print("audit passed", FOLDERS[k], flush=True)


def completed():
    return [k for k in ORDER if (paths(k)[1] / "controlled_manifest.json").is_file()]


def summary_files(update=False):
    done = completed()
    doc = [
        "# 十方向同骨干评测 · 12.12_v1",
        "",
        f"已核验 {len(done)}/10 个方向。每个方向使用五个种子，最强公平基线按开发集选择。差值为完整方法减该基线。各方向量纲不同，不按差值跨任务排名。",
        "",
        "| 阶段 | 方向 | 指标 | 测试均值 ± 标准差 | 基线 | 差值 | 95% 区间 | Holm p | 均值更好的消融 |",
        "|---|---|---|---:|---|---:|---:|---:|---|",
    ]
    audit = [
        "# 证据范围与后续研究",
        "",
        "同骨干结果均为任务迁移或机制验证。五种子通过表示数值和交付检查完成，投稿前仍需独立环境验证、原文算法逐项比对以及更广泛的数据复核。历史原任务复现见[附录](REPRODUCTION_REPORT.md)。",
        "",
    ]
    for i, k in enumerate(ORDER):
        folder, r, files = paths(k)
        name = FOLDERS[k]
        track = "A" if i < 4 else "B" if i < 8 else "C"
        m = module(k)
        if k not in done:
            doc.append(f"| {track} | {name} | 等待受控评测 | — | — | — | — | — | — |")
            continue
        d = load(files[0])
        pair = d["paired"]
        stat = d["test"]["statistics"][m.NAME][m.METRIC]
        better = (
            "、".join(x for x in m.ABLATIONS if d["test"]["paired"][x]["delta"] < 0)
            or "无"
        )
        doc.append(
            f"| {track} | [{name}]({name}/REPORT.md) | {m.METRIC} | {est(stat)} | {d['lock']['selected']} | {fmt(pair['delta'])} | {ci(pair)} | {fmt(pair['holm'])} | {better} |"
        )
        audit += ["## " + name, "", m.INFO, "", m.THEORY, ""]
    doc += [
        "",
        "[原任务复现](REPRODUCTION_REPORT.md) · [证据与限制](NEXT_STEP_AUDIT.md) · [执行与恢复](controlled/README.md)",
    ]
    for file, rows in [("SUMMARY_REPORT.md", doc), ("NEXT_STEP_AUDIT.md", audit)]:
        p = ROOT / file
        content = "\n".join(rows).rstrip() + "\n"
        if update:
            write(p, content)
        check(p.read_text() == content, "root summary drift " + file)


def audit():
    for k in completed():
        verify(k)
    summary_files()
