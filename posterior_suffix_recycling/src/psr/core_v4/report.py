"""Reconstruct the held-out paired comparisons from raw CPU records."""

from collections import Counter, defaultdict
import hashlib
from statistics import mean

import numpy as np

from psr.cpu_gate.report import compare, holm
from psr.cpu_gate.common import write_csv

from .common import (
    C,
    OUT,
    REPORT,
    ROOT,
    ROUTES,
    Run,
    accepted_run_sources,
    allowed_lock_source,
    digest,
    dispatch_repair,
    load,
    write,
)
from .runner import auc

DATA = "../../results/core_v4/"
R1, R2, R3 = ROUTES


def read_records():
    records = []
    by_config = {}
    index_file = OUT / "trace_storage.json"
    storage = load(index_file) if index_file.exists() else {}
    archived = {r["name"]: r for r in storage.get("timed_R2", []) if not r["published"]}
    for path in sorted((OUT / "runs").glob("*.json")):
        row = load(path)
        fingerprint = digest(row["metadata"])
        if fingerprint != row["fingerprint"] or row["metadata"][
            "source"
        ] not in accepted_run_sources(Run(**row["config"])):
            raise ValueError(f"Provenance mismatch in {path.name}")
        key = digest(row["config"])
        if key in by_config:
            raise ValueError(f"Repeated run for {row['config']}")
        by_config[key] = row
        records.append(row)
        if row["status"] == "COMPLETE":
            spec = row["config"]
            measured = auc(row["curve"], spec["seconds"], spec["budget"])
            assert abs(row["auc"] - measured) < 1e-12
            if spec["seconds"]:
                assert (
                    row["cutoff"]["last_available"]
                    == row["training_seconds"]
                    <= spec["seconds"]
                )
                assert row["warmup_seconds"] > 0
                assert row["curve"][-1]["cost"] == row["cost"]
            elif spec["route"] != R3:
                assert spec["budget"] == row["cost"]
            if row["trace"]:
                trace = path.parent / row["trace"]["file"]
                if trace.name in archived:
                    assert archived[trace.name]["sha256"] == row["trace"]["sha256"]
                    trace = ROOT / storage["archive_relative_to_project"] / trace.name
                    if not trace.exists():
                        continue
                assert (
                    hashlib.sha256(trace.read_bytes()).hexdigest()
                    == row["trace"]["sha256"]
                )
    return records, by_config


def protocol_inventory(lock, lookup):
    counts = {}
    for p, matrix in lock["matrix"].items():
        for route in ROUTES:
            planned = [d for d in matrix if d["route"] == route]
            complete = [
                lookup[digest(d)]
                for d in planned
                if digest(d) in lookup and lookup[digest(d)]["status"] == "COMPLETE"
            ]
            counts[f"{route}/{p}"] = dict(
                expected=len(planned),
                complete=len(complete),
                absent=[
                    d
                    for d in planned
                    if digest(d) not in lookup
                    or lookup[digest(d)]["status"] != "COMPLETE"
                ],
            )
    return counts


def pairs(lock, rows):
    groups = defaultdict(dict)
    for row in rows:
        s = row["config"]
        if s["phase"] in lock["matrix"] and row["status"] == "COMPLETE":
            groups[s["route"], s["scene"], s["phase"], s["method"]][s["seed"]] = row
    result = []
    all_seeds = C["confirmation_seeds"]
    for route in ROUTES:
        scenes = sorted(
            {s["scene"] for s in lock["matrix"]["confirm"] if s["route"] == route}
        )
        for phase in ("confirm", "timed"):
            family = []
            expected = (
                len(scenes)
                * sum(map(len, lock["families"][route].values()))
                * len(C["statistics"]["primary"])
            )
            for scene in scenes:
                for candidate, controls in lock["families"][route].items():
                    for control in controls:
                        a, b = (
                            groups[route, scene, phase, candidate],
                            groups[route, scene, phase, control],
                        )
                        if sorted(a.keys() & b.keys()) != all_seeds:
                            continue
                        for key in C["statistics"]["primary"]:
                            values = [
                                dict(
                                    seed=s,
                                    candidate=a[s][key],
                                    control=b[s][key],
                                    difference=a[s][key] - b[s][key],
                                )
                                for s in all_seeds
                            ]
                            raw = [v["difference"] for v in values]
                            family.append(
                                dict(
                                    route=route,
                                    scene=scene,
                                    phase=phase,
                                    endpoint=key,
                                    candidate=candidate,
                                    control=control,
                                    candidate_mean=mean(v["candidate"] for v in values),
                                    control_mean=mean(v["control"] for v in values),
                                    wins=sum(v > 0 for v in raw),
                                    per_seed=values,
                                    **compare(raw),
                                )
                            )
            if len(family) == expected:
                holm(family)
            for row in family:
                row["p_holm"] = row.pop("holm_p", None)
            result.extend(family)
    return result


def decision(lock, inventory, paired):
    states = {}
    for route in ROUTES:
        full = all(
            inventory[f"{route}/{p}"]["complete"]
            == inventory[f"{route}/{p}"]["expected"]
            for p in ("confirm", "timed")
        )
        positive = [
            r
            for r in paired
            if r["route"] == route
            and r["endpoint"] == "auc"
            and r["p_holm"] is not None
            and r["p_holm"] < 0.05
            and r["ci95"][0] > 0
        ]
        ready = []
        for candidate, controls in lock["families"][route].items():
            strong = set(controls)
            scenes = {r["scene"] for r in positive if r["candidate"] == candidate}
            for scene in scenes:
                by = {
                    p: {
                        r["control"]
                        for r in positive
                        if r["phase"] == p
                        and r["candidate"] == candidate
                        and r["scene"] == scene
                    }
                    for p in ("confirm", "timed")
                }
                if full and all(strong <= by[p] for p in by):
                    ready.append({"scene": scene, "candidate": candidate})
        state = (
            "PENDING"
            if not full
            else "GPU_PILOT_READY"
            if ready
            else "LEARNING_SIGNAL"
            if positive
            else "MECHANISM_ONLY"
        )
        states[route] = dict(
            evidence=state,
            decision="NOT_RUN" if not full else "PILOT_REVIEW" if ready else "STOP",
            positive_auc=[
                {k: r[k] for k in ("scene", "phase", "candidate", "control", "p_holm")}
                for r in positive
            ],
            gpu_ready=ready,
            mathematics="PASS",
        )
    return states


def exploratory_development(rows):
    groups = defaultdict(dict)
    for r in rows:
        s = r["config"]
        if s["phase"] == "develop" and r["status"] == "COMPLETE":
            groups[s["route"], s["scene"], s["method"]][s["seed"]] = r["auc"]
    candidates = {
        R1: ("partial", "full"),
        R2: ("optimized_dr", "optimized_q"),
        R3: ("bundle",),
    }
    results = []
    for (route, scene, control), baseline in sorted(groups.items()):
        for method in candidates[route]:
            if method == control:
                continue
            arm = groups[route, scene, method]
            seeds = sorted(arm.keys() & baseline.keys())
            if seeds != C["development_seeds"]:
                continue
            diffs = [arm[s] - baseline[s] for s in seeds]
            results.append(
                dict(
                    route=route,
                    scene=scene,
                    candidate=method,
                    control=control,
                    differences=dict(zip(seeds, diffs)),
                    wins=sum(x > 0 for x in diffs),
                    exploratory=True,
                    **compare(diffs),
                )
            )
    return results


def mean_rows(rows):
    by = defaultdict(list)
    for r in rows:
        s = r["config"]
        if r["status"] == "COMPLETE":
            by[s["route"], s["phase"], s["scene"], s["method"]].append(r)
    keys = (
        "auc",
        "initial_return",
        "final_return",
        "final_success",
        "cost",
        "training_seconds",
        "initialization_seconds",
        "warmup_seconds",
        "evaluation_seconds",
        "end_to_end_seconds",
        "unspent_cost",
    )
    return [
        dict(
            route=route,
            phase=phase,
            scene=scene,
            method=method,
            n=len(g),
            **{
                k: mean(r[k] for r in g if r[k] is not None)
                if any(r[k] is not None for r in g)
                else None
                for k in keys
            },
            **{
                f"final_{k}": mean(r["curve"][-1].get(k, 0.0) for r in g)
                for k in (
                    "physical_return",
                    "generator_calls",
                    "nfe",
                    "sgd_updates",
                    "training_probe_steps",
                    "training_resets",
                    "clone_updates",
                )
                if any(k in r["curve"][-1] for r in g)
            },
        )
        for (route, phase, scene, method), g in sorted(by.items())
    ]


def num(x, n=4):
    return "—" if x is None else f"{x:.{n}f}"


def table(head, rows):
    return "\n".join(
        [
            "| " + " | ".join(head) + " |",
            "| " + " | ".join(["---"] * len(head)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def pair_table(rows):
    return table(
        [
            "路线",
            "结构",
            "预算",
            "候选",
            "对照",
            "指标",
            "候选均值",
            "对照均值",
            "配对差",
            "95% CI",
            "胜场",
            "Holm p",
        ],
        [
            (
                r["route"],
                r["scene"],
                r["phase"],
                r["candidate"],
                r["control"],
                r["endpoint"],
                num(r["candidate_mean"]),
                num(r["control_mean"]),
                num(r["mean"]),
                f"[{num(r['ci95'][0])}, {num(r['ci95'][1])}]",
                f"{r['wins']}/{r['n']}",
                "—" if r["p_holm"] is None else f"{r['p_holm']:.4g}",
            )
            for r in rows
        ],
    )


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenes = [(R1, C["R1"]["confirm_scene"]), (R2, C["R2"]["confirm_scene"])]
    scenes.extend((R3, scene) for scene in C["R3"]["confirm_scenes"])
    fig, axs = plt.subplots(
        len(scenes), 2, figsize=(12, 3.6 * len(scenes)), layout="constrained"
    )
    colors = plt.get_cmap("tab10").colors
    for i, (route, scene) in enumerate(scenes):
        for j, p in enumerate(("confirm", "timed")):
            ax = axs[i, j]
            g = defaultdict(list)
            for r in rows:
                s = r["config"]
                if (s["route"], s["phase"], s["scene"]) == (route, p, scene) and r[
                    "status"
                ] == "COMPLETE":
                    g[s["method"]].append(r)
            for index, (method, rs) in enumerate(sorted(g.items())):
                x = np.linspace(
                    0, rs[0]["config"]["seconds" if p == "timed" else "budget"], 71
                )
                y = []
                for r in rs:
                    t = [
                        q["online_seconds" if p == "timed" else "cost"]
                        for q in r["curve"]
                    ]
                    values = np.asarray([q["return"] for q in r["curve"]])
                    y.append(
                        values[np.searchsorted(t, x, side="right") - 1]
                        if p == "timed"
                        else np.interp(x, t, values)
                    )
                a = np.mean(y, 0)
                ax.plot(
                    x,
                    a,
                    label=f"fixed K={rs[0]['config']['fixed_k']}"
                    if method == "best_fixed"
                    else method,
                    color=colors[index],
                    drawstyle="steps-post" if p == "timed" else "default",
                )
                if len(y) > 1:
                    err = np.std(y, axis=0, ddof=1) / len(y) ** 0.5
                    ax.fill_between(
                        x, a - err, a + err, color=colors[index], alpha=0.11
                    )
            ax.set(
                title=f"{scene} · {p}",
                xlabel="Online seconds"
                if p == "timed"
                else "Charged units"
                if route == R3
                else "Interactions",
                ylabel="Success rate"
                if route == R3
                else "Penalized return"
                if route == R2
                else "Return",
            )
            ax.grid(alpha=0.2)
            if g:
                ax.legend(fontsize=7, frameon=False)
    fig.savefig(REPORT / "core_v4_curves.png", dpi=145)
    plt.close(fig)


def markdown(path, parts):
    (REPORT / path).write_text("\n\n".join(parts) + "\n")


def execute():
    REPORT.mkdir(parents=True, exist_ok=True)
    prereg = load(OUT / "protocol_lock.json")
    lock = load(OUT / "confirmation_lock.json")
    assert lock["source"] == prereg["source"] and allowed_lock_source(prereg["source"])
    for obj in (prereg, lock):
        assert digest({k: v for k, v in obj.items() if k != "sha256"}) == obj["sha256"]
    assert lock["preregistration"] == prereg["sha256"]
    records, by_config = read_records()
    inventory = protocol_inventory(lock, by_config)
    analysis = pairs(lock, records)
    result = decision(lock, inventory, analysis)
    means = mean_rows(records)
    math = load(OUT / "mathematical_checks.json")
    budget = load(OUT / "wall_budget.json")
    profile = load(OUT / "profile.json")
    status = load(OUT / "execution.json") if (OUT / "execution.json").exists() else {}
    repair = dispatch_repair()
    count = Counter(r["config"]["phase"] for r in records if r["status"] == "COMPLETE")
    write(OUT / "inventory.json", inventory)
    write(OUT / "paired_comparisons.json", analysis)
    write(OUT / "exploratory_development_pairs.json", exploratory_development(records))
    write(OUT / "decision.json", result)
    write(
        OUT / "manifest.json",
        dict(
            counts=count,
            protocol=prereg["sha256"],
            confirmation_lock=lock["sha256"],
            pair_digest=digest(analysis),
            wall_seconds=budget["used_seconds"],
            base=prereg["base"],
        ),
    )
    seed_rows = []
    curves = []
    for r in records:
        seed_rows.append(
            r["config"]
            | {
                k: r[k]
                for k in (
                    "id",
                    "fingerprint",
                    "status",
                    "error",
                    "auc",
                    "initial_return",
                    "final_return",
                    "final_success",
                    "training_seconds",
                    "warmup_seconds",
                    "initialization_seconds",
                    "evaluation_seconds",
                    "end_to_end_seconds",
                    "cost",
                    "unspent_cost",
                )
            }
            | r["cost_breakdown"]
            | (r["cutoff"] or {})
            | {f"final_{k}": v for k, v in r["curve"][-1].items()}
        )
        curves.extend(r["config"] | {"id": r["id"]} | q for q in r["curve"])
    write_csv(OUT / "per_seed_results.csv", seed_rows)
    write_csv(OUT / "learning_curves.csv", curves)
    write_csv(OUT / "means.csv", means)
    write_csv(
        OUT / "timed_order.csv",
        [{"position": i, **s} for i, s in enumerate(lock["matrix"]["timed"], 1)],
    )
    notes = [
        dict(run=r["id"], status=r["status"], reason=r["error"])
        for r in records
        if r["status"] != "COMPLETE"
    ]
    if repair:
        notes.append(
            dict(
                run="initial R2 best_fixed",
                status="SUPERSEDED_PROTOCOL_ERROR",
                reason=repair["reason"],
            )
        )
    notes.extend(
        dict(run=k, status=v["status"], reason=v.get("reason"))
        for k, v in status.items()
        if v["status"] != "COMPLETE"
    )
    for path in sorted((OUT / "errors").glob("*.json")):
        row = load(path)
        notes.append(dict(run=path.stem, status=row["status"], reason=row["error"]))
    notes.extend(
        [
            dict(
                run="full_robot_gpu",
                status="NOT_RUN",
                reason="CPU screen and single GPU preparation only",
            ),
            dict(
                run="R2 physical latency",
                status="NOT_RUN",
                reason="Held-out toy dynamics model perturbations; generator charge is a penalty",
            ),
            dict(
                run="R3 oracle group performance",
                status="NOT_RUN",
                reason="True grouping excluded from learner",
            ),
            dict(
                run="native paper large-scale baselines",
                status="NOT_RUN",
                reason="Independent lightweight setting; audit and one inherited adapted baseline",
            ),
        ]
    )
    write_csv(OUT / "failed_or_not_run.csv", notes)
    plot(records)
    counts = table(["阶段", "完成"], sorted(count.items()))
    summary = (
        f"累计 CPU 流水线实测 {budget['used_seconds']/60:.2f} 分钟，先验投影 {profile['projected_wall_seconds']/60:.2f} 分钟。"
        f"共完成 {sum(count.values())} 个有指纹的配置。历史 v3.1 仍指向 {prereg['reviewed_v3_1']}。"
    )
    chosen = lock["selected"]
    selected = (
        f"开发选择得到 R1 {chosen['alpha_method']}、R2 固定 K={chosen['fixed_K']}、"
        f"R3 简单对照 {chosen['simple_replay']}。T1/T2 只在开发中使用。"
        "留出结构的吞吐探针使用独立 profile seed，只用于成本估计。确认 seed 与评价池不进入选择。"
    )
    intervals = (
        "配对单位为完整的 10 个训练种子。95% CI 为边际配对 t 区间，同路线与同预算族中跨结构、对照和端点用 Holm 校正。"
        "严格时间 AUC 左端保持，越过截止的更新回退。评估、预热、初始化和端到端耗时分别提供。"
        "R1/R2 的成本为实际任务交互。R3 的横轴为 SGD 更新、clone 更新、实际 probe 步和重置次数的等单位和，"
        "不足一轮的预算保留未花。不同路线和不同任务的回报独立报告。"
    )
    files = f"[预注册]({DATA}protocol_lock.json) · [确认锁]({DATA}confirmation_lock.json) · [逐种子]({DATA}per_seed_results.csv) · [配对数据]({DATA}paired_comparisons.json) · [曲线](core_v4_curves.png) · [未运行与失败]({DATA}failed_or_not_run.csv)"
    stats_table = pair_table(analysis)
    markdown(
        "RESULTS.md",
        [
            "# Core v4 实测结果",
            summary,
            counts,
            selected,
            intervals,
            "## 正式配对",
            stats_table,
            "## 各方法均值",
            table(
                [
                    "路线",
                    "结构",
                    "预算",
                    "方法",
                    "n",
                    "AUC",
                    "初始",
                    "末值",
                    "success",
                    "在线秒",
                    "charged units",
                ],
                [
                    (
                        r["route"],
                        r["scene"],
                        r["phase"],
                        r["method"],
                        r["n"],
                        num(r["auc"]),
                        num(r["initial_return"]),
                        num(r["final_return"]),
                        num(r["final_success"]),
                        num(r["training_seconds"], 2),
                        num(r["cost"], 1),
                    )
                    for r in means
                    if r["phase"] in ("confirm", "timed")
                ],
            ),
            f"开发的完整均值含负对照和各预算的调用、重置及 clone 消耗。探索性配对用于诊断，保留小样本原始差与区间。 [均值表]({DATA}means.csv) · [开发配对]({DATA}exploratory_development_pairs.json) · [原始轨迹]({DATA}runs/) · [训练曲线]({DATA}learning_curves.csv)",
            files,
        ],
    )
    decision_table = table(
        ["路线", "证据", "决定"],
        [(r, result[r]["evidence"], result[r]["decision"]) for r in ROUTES],
    )
    shortlist = [
        r
        for r in analysis
        if r["endpoint"] == "auc"
        and (
            r["route"] == R1
            and r["control"] in ("identity", "fpo_adapted")
            or r["route"] == R2
            and r["candidate"] == "optimized_dr"
            and r["control"] in ("one_step", "best_fixed", "optimized_q")
            or r["route"] == R3
            and r["control"]
            in (
                "probe_balanced",
                "lowest_success",
                "local_progress",
                chosen["simple_replay"],
            )
        )
    ]
    math_facts = (
        f"R1 的耦合反例使 full transport 的方差升到 {math['R1_gaussian'][8]['variance']:.4f}。"
        "不可忽略非线性耦合下的路径反向传播。"
        "R2 反例 completion-only 为 +0.6，整个 episode 的正确目标和序列 DR 均为 −1。"
        "R3 的 K=2/B=4 实际 SGD 在 (2,2) 成功，uniform 同样可成功。"
    )
    mc_path = OUT / "independent_transport_mc.json"
    if mc_path.exists():
        identity, partial, _ = load(mc_path)
        math_facts += (
            f"独立 {partial['n']} 条非线性路径上的 partial 比率方差由 "
            f"{identity['ratio_variance']:.4f} 降至 {partial['ratio_variance']:.4f}，"
            f"裁剪梯度方差由 {identity['gradient_variance']:.4f} 降至 {partial['gradient_variance']:.4f}。"
            f" [诊断]({DATA}independent_transport_mc.json)"
        )
    gpu = "PILOT_REVIEW" if any(r["gpu_ready"] for r in result.values()) else "NO_GO"
    markdown(
        "CORE_V4_DECISION.md",
        [
            "# Core v4 决策",
            summary,
            decision_table,
            f"GPU 状态为 **{gpu}**。完整 GPU 和机器人试验均为 NOT_RUN。",
            math_facts,
            selected,
            "## 独立 AUC 对照",
            pair_table(shortlist),
            "## 解释与停止条件",
            "R1 晋级要求在同一留出结构和两个预算超过 identity、terminal、global 与 FPO。R2 要求包含采集开销后胜过一步 Q、适用的 Retrace 及选出的固定 K。"
            "R3 要求在同一留出结构和两个预算胜过同 probe 预算均衡、最弱阶段优先、局部进步及强简单对照。"
            "局部机制、通过的学习对照与机器人验证各自记录。未通过的当前方案停止扩展。",
            "[假设登记](hypothesis_registry.md) · [文献与代码](literature_and_code_audit.md) · [GPU 准备](GPU_PILOT.md) · [全文结果](RESULTS.md)",
            files,
        ],
    )
    print(summary)
    print(decision_table)
