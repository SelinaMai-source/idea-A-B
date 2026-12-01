"""Rebuild the v3.1 tables and decisions from the frozen record inventory."""

from collections import Counter, defaultdict
import json
from statistics import mean
from time import time

import numpy as np

from psr.cpu_gate.report import compare, holm
from psr.utils import ROOT, sha256

from .common import (
    A1,
    A2,
    A3,
    C,
    E,
    FPO,
    GLOBAL,
    PAPER,
    TERMINAL,
    OUT,
    REPORT,
    csv,
    digest,
    read,
    source,
    write,
)
from .runner import step_auc
from .workflow import FAMILIES, TASKS, a_selection

ENDPOINT = {
    "return_auc": "auc",
    "strict_causal_return_auc": "auc",
    "final_return": "final_return",
    "deadline_return": "final_return",
    "final_success": "final_success",
    "deadline_success": "final_success",
}
DATA = "../../results/cpu_gate_v3_1/"


def collect():
    rows = []
    for p in sorted((OUT / "runs").glob("*.json")):
        record = json.loads(p.read_text())
        if digest(record["metadata"]) != record["fingerprint"]:
            raise ValueError(f"Corrupt run {p.name}")
        if source(record["config"]["task"]) != record["metadata"]["source_sha256"]:
            raise ValueError(f"Run source no longer matches {p.name}")
        rows.append(record)
    return rows


def verify_inventory(rows, lock):
    if (
        digest({k: v for k, v in lock.items() if k != "lock_sha256"})
        != lock["lock_sha256"]
    ):
        raise ValueError("Protocol lock digest mismatch")
    by = {}
    for r in rows:
        key = digest(r["config"])
        if key in by:
            raise ValueError(f"Duplicate frozen config {r['id']}")
        by[key] = r
    groups = {"development": lock["dev_expected"], **lock["confirmation"]}
    out = {}
    for stage, specs in groups.items():
        ids = []
        missing = []
        for s in specs:
            r = by.get(digest(s))
            if r is None or r["status"] != "COMPLETE":
                missing.append(s)
                continue
            if s["seconds"]:
                if not (
                    0 < r["training_seconds"] <= s["seconds"]
                    and r["warmup_seconds"] > 0
                ):
                    raise ValueError(f"Invalid training clock for {r['id']}")
                x = r["cutoff"]
                if not (
                    x["last_available_seconds"] == r["training_seconds"]
                    and x["actual_including_crossing_update_seconds"] >= s["seconds"]
                    and r["curve"][-1]["interactions"] == r["interactions"]
                    and np.isclose(
                        step_auc(r["curve"], s["seconds"]), r["auc"], rtol=1e-13
                    )
                ):
                    raise ValueError(
                        f"Invalid cutoff or future actor use for {r['id']}"
                    )
            elif r["interactions"] != s["budget"]:
                raise ValueError(f"Invalid interaction count for {r['id']}")
            ids.append(r["id"])
        out[stage] = dict(
            expected=len(specs), complete=len(ids), ids=ids, missing=missing
        )
    e_tasks = defaultdict(list)
    for r in rows:
        if r["status"] == "COMPLETE" and r["config"]["stage"] in (
            "confirm_e",
            "time_e",
        ):
            e_tasks[r["config"]["seed"]].append(r)
    for seed, group in e_tasks.items():
        assert len({r["metadata"]["actor_init"] for r in group}) == 1, seed
        assert len({r["metadata"]["critic_init"] for r in group}) == 1, seed
    pools = {}
    bc_by_seed = {}
    for r in rows:
        prov = r["metadata"].get("provenance", {})
        s = r["config"]
        if not prov:
            continue
        key = (s["task"], s["eval_seed"])
        pool = pools.setdefault(key, prov["eval_pool"])
        assert pool == prov["eval_pool"]
        if s["task"] == "T1":
            bc = bc_by_seed.setdefault(
                s["seed"], (prov["dataset_sha256"], prov["BC_sha256"])
            )
            assert bc == (prov["dataset_sha256"], prov["BC_sha256"])
    assert len(bc_by_seed) == len({x[0] for x in bc_by_seed.values()})
    out["evaluation_pools"] = {f"{t}-{s}": v for (t, s), v in sorted(pools.items())}
    return out


def paired_stats(rows, lock):
    by = defaultdict(dict)
    for r in rows:
        s = r["config"]
        if r["status"] == "COMPLETE" and s["stage"] in FAMILIES:
            by[s["stage"], s["task"], s["method"]][s["seed"]] = r
    result = []
    for stage, family in lock["families"].items():
        arms = []
        if stage == "confirm_a":
            for t in lock["development"]["A"]["tasks"]:
                arms.append((t, A3, [A2, A1, TERMINAL, GLOBAL, PAPER[t]]))
        else:
            arms.append(("T2", family["candidate"], family["controls"]))
        paired = []
        for task, candidate, controls in arms:
            a = by[stage, task, candidate]
            for control in controls:
                b = by[stage, task, control]
                if sorted(a.keys() & b.keys()) != C["confirmation_seeds"]:
                    continue
                for endpoint in family["endpoints"]:
                    key = ENDPOINT[endpoint]
                    pairs = []
                    for seed in C["confirmation_seeds"]:
                        u, v = a[seed][key], b[seed][key]
                        if u is None or v is None:
                            break
                        pairs.append(
                            dict(seed=seed, candidate=u, control=v, difference=u - v)
                        )
                    if len(pairs) != len(C["confirmation_seeds"]):
                        continue
                    diff = [p["difference"] for p in pairs]
                    paired.append(
                        dict(
                            stage=stage,
                            task=task,
                            endpoint=endpoint,
                            candidate=candidate,
                            control=control,
                            candidate_mean=mean(p["candidate"] for p in pairs),
                            control_mean=mean(p["control"] for p in pairs),
                            wins=sum(x > 0 for x in diff),
                            per_seed=pairs,
                            **compare(diff),
                        )
                    )
        expected = sum(len(c) for _, _, c in arms) * len(family["endpoints"])
        if len(paired) == expected:
            holm(paired)
        for row in paired:
            row["p_holm"] = row.pop("holm_p", None)
            row["primary_family_complete"] = len(paired) == expected
        result.extend(paired)
    return result


def summarize(rows):
    grouped = defaultdict(list)
    for r in rows:
        if r["status"] != "COMPLETE":
            continue
        s = r["config"]
        keys = (
            s["stage"],
            s["task"],
            s["method"],
            s["critic_protocol"],
            s["lr"],
            s["radius"],
            s["budget"],
        )
        grouped[keys].append(r)
    out = []
    fields = (
        "auc",
        "initial_return",
        "initial_success",
        "final_return",
        "final_success",
        "training_seconds",
        "evaluation_seconds",
        "warmup_seconds",
        "initialization_seconds",
        "bc_seconds",
        "end_to_end_seconds",
        "interactions",
    )
    for (stage, task, method, critic, lr, radius, budget), group in sorted(
        grouped.items()
    ):
        out.append(
            dict(
                stage=stage,
                task=task,
                method=method,
                critic=critic,
                lr=lr,
                radius=radius,
                budget=budget,
                n=len(group),
                **{
                    key: mean(r[key] for r in group if r[key] is not None)
                    if any(r[key] is not None for r in group)
                    else None
                    for key in fields
                },
                mean_overshoot_seconds=mean(
                    r["cutoff"]["overshoot_seconds"] for r in group
                )
                if stage == "time_e"
                else None,
            )
        )
    return out


def timing_cost(shares):
    seconds = sum(r["training_seconds"] for r in shares)
    keys = (
        "sampling_seconds",
        "setup_and_posterior_seconds",
        "metric_seconds",
        "line_search_seconds",
        "projection_seconds",
        "critic_seconds",
        "critic_steps",
        "actor_steps",
        "line_search_accepted",
    )
    out = dict(total_training_seconds=seconds)
    for key in keys:
        total = sum(r["diagnostics"].get(key, [0, 0])[0] for r in shares)
        n = sum(r["diagnostics"].get(key, [0, 0])[1] for r in shares)
        out[key] = total
        if key.endswith("_seconds") and seconds:
            out[key.removesuffix("_seconds") + "_fraction"] = total / seconds
        elif n:
            out[key + "_per_update"] = total / n
    return out


def mechanism_stats(rows):
    out = []
    by = defaultdict(list)
    for row in rows:
        by[row["task"], row["comparison"], row["method"]].append(row)
    for t in ("LinearContext", "LinearSequence"):
        for kind in ("raw", "execution_kl_matched"):
            for m in (
                "F_X_mean_log",
                "F_X_log_mean",
                "F_M_mean_log",
                "F_M_log_mean",
                "exact_U",
                "exact_Y",
            ):
                group = by[t, kind, m]
                if not group:
                    continue
                out.append(
                    dict(
                        task=t,
                        comparison=kind,
                        method=m,
                        n=len(group),
                        **{
                            key: mean(r[key] for r in group)
                            for key in (
                                "reward_gain",
                                "KL_Y",
                                "KL_U",
                                "KL_X",
                                "gradient_relative_error",
                                "gradient_cosine",
                                "direction_cosine_to_pop_gradient",
                                "step_norm",
                                "backtracks",
                                "setup_seconds",
                                "update_seconds",
                            )
                        },
                    )
                )
    return out


def metric_stability(rows):
    reference = {
        (r["task"], r["seed"], r["method"]): r
        for r in rows
        if r["n"] == max(C["independent_diagnostics"]["metric_sizes"])
    }
    groups = defaultdict(list)
    for r in rows:
        groups[r["task"], r["method"], r["n"]].append(r)
    summary = []
    for (task, method, n), group in sorted(groups.items()):
        row = dict(task=task, method=method, n=n, block_count=len(group))
        for key in ("FX", "FM"):
            deviations = []
            for r in group:
                full = reference[task, r["seed"], method][key]
                if full > 0:
                    deviations.append(abs(r[key] / full - 1))
            row[key + "_mean_relative_abs_deviation"] = (
                mean(deviations) if deviations else None
            )
        summary.append(row)
    return summary


def critic_deltas(rows):
    by = {
        (s["task"], s["method"], s["seed"], s["critic_protocol"]): r["auc"]
        for r in rows
        if (s := r["config"])["stage"] == "critic" and r["status"] == "COMPLETE"
    }
    return [
        (t, m, mean(diffs), sum(x > 0 for x in diffs), len(diffs))
        for t in TASKS
        for m in (A1, A2, A3)
        if (
            diffs := [
                by[t, m, s, "ppo_aligned"] - by[t, m, s, "original"]
                for s in C["development_seeds"]
                if all(
                    (t, m, s, protocol) in by
                    for protocol in ("original", "ppo_aligned")
                )
            ]
        )
    ]


def conclusions(lock, inventory, pairs, mech):
    def wins(stage, control):
        endpoint = "return_auc" if stage == "confirm_e" else "strict_causal_return_auc"
        return any(
            r["stage"] == stage
            and r["control"] == control
            and r["endpoint"] == endpoint
            and r["p_holm"] is not None
            and r["p_holm"] < 0.05
            and r["ci95"][0] > 0
            for r in pairs
        )

    e_done = all(
        inventory[s]["expected"] == inventory[s]["complete"]
        for s in ("confirm_e", "time_e")
    )
    if not e_done:
        e = "PENDING_OR_INCOMPLETE"
    elif all(
        wins(s, m) for s in ("confirm_e", "time_e") for m in (TERMINAL, GLOBAL, FPO)
    ):
        e = "LEARNING_AND_TIME_ADVANTAGE"
    elif any(wins(s, m) for s in ("confirm_e", "time_e") for m in (TERMINAL, GLOBAL)):
        e = "COMPONENT_ONLY"
    else:
        e = "NO_REPLICATED_ADVANTAGE"
    a_dev = lock["development"]["A"]
    if not a_dev["tasks"]:
        a = (
            "STOP_CURRENT_A"
            if not inventory["development"]["missing"]
            else "DEVELOPMENT_INCOMPLETE"
        )
    else:
        a_done = (
            inventory["confirm_a"]["expected"] == inventory["confirm_a"]["complete"]
        )
        a_support = []
        for task in a_dev["tasks"]:
            found = {
                r["control"]
                for r in pairs
                if r["stage"] == "confirm_a"
                and r["task"] == task
                and r["p_holm"] is not None
                and r["p_holm"] < 0.05
                and r["ci95"][0] > 0
            }
            if {TERMINAL, GLOBAL, PAPER[task]} <= found:
                a_support.append(task)
        a = (
            "LOCAL_ADVANTAGE"
            if a_support
            else "STOP_CURRENT_A"
            if a_done
            else "PENDING_OR_INCOMPLETE"
        )
    matched = {
        (r["task"], r["method"]): r["reward_gain"]
        for r in mech
        if r["comparison"] == "execution_kl_matched"
    }
    mechanism = dict(
        **{
            t: dict(
                F_M_minus_F_X=matched[t, "F_M_mean_log"] - matched[t, "F_X_mean_log"],
                fixed_F_X_constraint_effect=matched[t, "F_X_log_mean"]
                - matched[t, "F_X_mean_log"],
                fixed_F_M_constraint_effect=matched[t, "F_M_log_mean"]
                - matched[t, "F_M_mean_log"],
                exact_Y_minus_exact_U=matched[t, "exact_Y"] - matched[t, "exact_U"],
            )
            for t in ("LinearContext", "LinearSequence")
        }
    )
    return dict(
        A=a,
        E=e,
        Pendulum=lock["development"]["Pendulum"]["status"],
        GPU="NO_GO",
        novelty="NOT_ESTABLISHED",
        matched_KL_mechanism=mechanism,
        E_confirm_auc_positive_controls=[
            m for m in (TERMINAL, GLOBAL, FPO) if wins("confirm_e", m)
        ],
        E_time_auc_positive_controls=[
            m for m in (TERMINAL, GLOBAL, FPO) if wins("time_e", m)
        ],
    )


def num(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}"


def table(columns, rows):
    return "\n".join(
        [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
            *["| " + " | ".join(map(str, r)) + " |" for r in rows],
        ]
    )


def paired_table(pairs):
    return table(
        [
            "阶段",
            "任务",
            "指标",
            "对照",
            "候选均值",
            "对照均值",
            "配对差",
            "95% CI",
            "胜场",
            "Holm p",
        ],
        [
            (
                x["stage"],
                x["task"],
                x["endpoint"],
                x["control"],
                num(x["candidate_mean"]),
                num(x["control_mean"]),
                num(x["mean"]),
                f"[{num(x['ci95'][0])}, {num(x['ci95'][1])}]",
                f"{x['wins']}/{x['n']}",
                f"{x['p_holm']:.4g}" if x["p_holm"] is not None else "—",
            )
            for x in pairs
        ],
    )


def run_table(rows):
    return table(
        [
            "阶段",
            "任务",
            "方法",
            "critic",
            "LR",
            "半径",
            "n",
            "AUC",
            "初始回报",
            "最终回报",
            "成功率",
            "训练秒",
            "交互",
        ],
        [
            (
                r["stage"],
                r["task"],
                r["method"],
                r["critic"],
                r["lr"],
                r["radius"],
                r["n"],
                num(r["auc"]),
                num(r["initial_return"]),
                num(r["final_return"]),
                num(r["final_success"]),
                num(r["training_seconds"], 2),
                num(r["interactions"], 0),
            )
            for r in rows
        ],
    )


def development_text(decision):
    out = []
    for task, levels in decision["gains"].items():
        for radius, evidence in levels.items():
            gains = evidence["gains"]
            pieces = [
                f"{m} {num(v['mean'],5)}（{v['wins']}/{v['n']}）"
                for m, v in gains.items()
            ]
            out.append(
                f"- {task} 半径 {radius} 的 A3 配对 AUC 差为 "
                + "、".join(pieces)
                + "。"
            )
    return "\n".join(out)


def old_e_difference():
    import csv as read_csv

    p = ROOT / "results/cpu_gate_v3/per_seed_results.csv"
    scores = defaultdict(dict)
    with p.open() as handle:
        for row in read_csv.DictReader(handle):
            if row["stage"] == "confirm" and row["task"] == "T2":
                scores[row["method"]][row["seed"]] = float(row["auc"])
    return {
        m: mean(scores[E][seed] - scores[m][seed] for seed in scores[E])
        for m in (TERMINAL, GLOBAL, FPO)
    }


def figures(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")
    labels = [
        ("confirm_e", "T2 · interactions"),
        ("time_e", "T2 · strict causal time"),
        ("pendulum", "Pendulum-v1 · Gaussian PPO"),
    ]
    palette = {
        TERMINAL: "#184b92",
        GLOBAL: "#d58a21",
        E: "#457650",
        FPO: "#923a78",
        "sb3_gaussian_ppo": "#374c86",
    }
    for ax, (stage, title) in zip(axes, labels):
        groups = defaultdict(list)
        for r in rows:
            if r["status"] == "COMPLETE" and r["config"]["stage"] == stage:
                groups[r["config"]["method"], r["config"]["budget"]].append(r)
        for (method, budget), g in groups.items():
            time_based = stage == "time_e"
            x = np.linspace(0, C["time_seconds"] if time_based else budget, 101)
            y = []
            for r in g:
                key = "training_seconds" if time_based else "interactions"
                t = [p[key] for p in r["curve"]]
                vals = np.array([p["return"] for p in r["curve"]])
                y.append(
                    vals[np.searchsorted(t, x, side="right") - 1]
                    if time_based
                    else np.interp(x, t, vals)
                )
            y = np.asarray(y)
            color = palette[method]
            avg = y.mean(0)
            label = method if stage != "pendulum" else f"{method} ({budget:,})"
            ax.plot(
                x,
                avg,
                label=label,
                color=color,
                drawstyle="steps-post" if time_based else "default",
            )
            if len(y) > 1:
                se = y.std(0, ddof=1) / len(y) ** 0.5
                ax.fill_between(x, avg - se, avg + se, color=color, alpha=0.15)
        ax.set(
            title=title,
            xlabel="Online training seconds" if stage == "time_e" else "Interactions",
            ylabel="Return",
        )
        if groups:
            ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.2)
    fig.savefig(REPORT / "learning_curves.png", dpi=160)
    plt.close(fig)


def execute():
    rows = collect()
    lock = read("protocol_lock.json")
    inv = verify_inventory(rows, lock)
    observed_a, _ = a_selection(
        [r for r in rows if r["config"]["stage"] in ("critic", "radius")]
    )
    assert observed_a == lock["development"]["A"]
    mech = mechanism_stats(read("mechanism.json")["rows"])
    diagnostics = read("independent_diagnostics.json")
    diag = diagnostics["rows"]
    stability = metric_stability(diagnostics["metric_rows"])
    pairs = paired_stats(rows, lock)
    totals = summarize(rows)
    decision = conclusions(lock, inv, pairs, mech)
    stages = (
        read("confirmation_status.json")
        if (OUT / "confirmation_status.json").exists()
        else {}
    )
    prof = read("profile.json")
    cpu = read("wall_budget.json")
    report_path = REPORT
    report_path.mkdir(parents=True, exist_ok=True)
    write("inventory.json", inv)
    write("decision.json", decision)
    write("paired_comparisons.json", pairs)
    csv("mechanism_group_summary.csv", mech)
    csv("metric_stability_summary.csv", stability)
    csv("group_summary.csv", totals)
    csv(
        "per_seed_results.csv",
        [
            r["config"]
            | {
                k: r[k]
                for k in (
                    "id",
                    "status",
                    "error",
                    "fingerprint",
                    "auc",
                    "initial_return",
                    "initial_success",
                    "final_return",
                    "final_success",
                    "training_seconds",
                    "evaluation_seconds",
                    "initialization_seconds",
                    "warmup_seconds",
                    "bc_seconds",
                    "bc_sha256",
                    "end_to_end_seconds",
                    "interactions",
                    "segments",
                )
            }
            | {
                "dataset_sha256": r["metadata"]
                .get("provenance", {})
                .get("dataset_sha256")
            }
            | (r["cutoff"] or {})
            for r in rows
        ],
    )
    csv(
        "learning_curves.csv",
        [r["config"] | {"id": r["id"]} | p for r in rows for p in r["curve"]],
    )
    csv(
        "timed_method_order.csv",
        [
            {
                "position": i,
                "seed": s["seed"],
                "method": s["method"],
                "seconds": s["seconds"],
            }
            for i, s in enumerate(lock["confirmation"]["time_e"], 1)
        ],
    )
    notes = [
        dict(
            run=r["id"],
            status=r["status"],
            reason=r["error"] or "Run stopped at the wall cap",
        )
        for r in rows
        if r["status"] != "COMPLETE"
    ]
    for name, s in stages.items():
        if s["status"] != "COMPLETE":
            notes.append(dict(run=name, status=s["status"], reason=s.get("reason")))
    for p in sorted((OUT / "profile_attempts").glob("*/errors/*.json")) + sorted(
        (OUT / "errors").glob("*.json")
    ):
        r = json.loads(p.read_text())
        notes.append(
            dict(
                run=p.stem,
                status="ARCHIVED_FAILED" if "profile_attempts" in p.parts else "FAILED",
                reason=r["error"],
            )
        )
    pendulum = lock["development"]["Pendulum"]
    if (
        pendulum["status"] == "PASS_MINIMUM"
        and pendulum["budget"] == C["pendulum"]["first_budget"]
    ):
        notes.append(
            dict(
                run="Pendulum 524288",
                status="NOT_RUN",
                reason="131072 passed the frozen minimum",
            )
        )
    notes.extend(
        [
            dict(
                run="Analytic short learning",
                status="NOT_RUN",
                reason="One-step factorial answers the direction and constraint attribution; v3 already contains short learning",
            ),
            dict(
                run="Pendulum generative comparison",
                status="NOT_RUN",
                reason="v3.1 scope is the Gaussian PPO sanity control",
            ),
            dict(
                run="B learned gate, robot/GPU",
                status="NOT_RUN",
                reason="Outside the frozen scope",
            ),
        ]
    )
    csv("failed_or_not_run.csv", notes)
    timed_cost = {}
    for stage in sorted({r["config"]["stage"] for r in rows}):
        g = [
            r
            for r in rows
            if r["config"]["stage"] == stage and r["status"] == "COMPLETE"
        ]
        timed_cost[stage] = dict(
            runs=len(g),
            **{
                k: sum(r[k] for r in g)
                for k in (
                    "training_seconds",
                    "evaluation_seconds",
                    "initialization_seconds",
                    "warmup_seconds",
                    "end_to_end_seconds",
                )
            },
            discarded_time_seconds=sum(
                r["cutoff"]["discarded_update_seconds"] for r in g if r["cutoff"]
            ),
        )
    cost = []
    for task in TASKS:
        for method in (A1, A2, A3):
            for protocol in ("original", "ppo_aligned"):
                g = [
                    r
                    for r in rows
                    if r["config"]["stage"] == "critic"
                    and r["config"]["task"] == task
                    and r["config"]["method"] == method
                    and r["config"]["critic_protocol"] == protocol
                    and r["status"] == "COMPLETE"
                ]
                if g:
                    cost.append(
                        dict(
                            task=task, method=method, critic=protocol, **timing_cost(g)
                        )
                    )
    csv("cost_breakdown.csv", cost)
    write("timing.json", timed_cost)
    counts = Counter(r["config"]["stage"] for r in rows if r["status"] == "COMPLETE")
    manifest = dict(
        lock_sha256=lock["lock_sha256"],
        base_commit=lock["actual_base"],
        run_counts=counts,
        paired_stats_digest=digest(pairs),
        results_digest=digest([r["fingerprint"] for r in rows]),
        analysis_source_sha256=sha256(__file__),
        report_time_unix=time(),
        wall_seconds=cpu["used_seconds"],
        metric_sizes=C["independent_diagnostics"]["metric_sizes"],
        collected_old_policy_diagnostics=len(diag),
    )
    write("manifest.json", manifest)
    figures(rows)
    mechlines = []
    for task, d in decision["matched_KL_mechanism"].items():
        mechlines.append(
            f"- {task} 在执行 KL 0.01 下从 F_X 切换到 F_M 的精确回报增益差为 "
            f"{d['F_M_minus_F_X']:+.6f}。固定 Fisher 后两种约束得到同一校准方向和回报。"
            f"exact Y 与 exact U 的回报增益差为 {d['exact_Y_minus_exact_U']:+.6f}。"
        )
    diags = []
    for task in TASKS:
        for method in (A2, A3):
            g = [r for r in diag if r["task"] == task and r["method"] == method]
            if g:
                diags.append(
                    f"- {task} {method} 的训练批 surrogate 平均增益 {mean(x['train_surrogate_gain'] for x in g):.4f}，"
                    f"独立批为 {mean(x['heldout_surrogate_gain'] for x in g):.4f}。"
                    f"有 {sum(x['train_bound_below_heldout_estimate'] for x in g)}/{len(g)} 个经验训练界低于独立估计，"
                    f"有 {sum(x['heldout_constraint_crosses_nominal_radius'] for x in g)}/{len(g)} 个更新在独立估计中超过名义半径。"
                )
    mechtext = "\n".join(mechlines)
    devtext = development_text(lock["development"]["A"])
    head = (
        f"当前完成 {sum(counts.values())} 个训练运行，含 {counts['profile']} 个吞吐探针、"
        f"{counts['critic']+counts['radius']} 个 A 开发运行、{counts['pendulum']} 个 Pendulum 正对照、"
        f"{counts['confirm_e']} 个 E 等交互、{counts['time_e']} 个 E 60 秒和 {counts['confirm_a']} 个 A 确认。"
        f" 实测流水线墙钟 {cpu['used_seconds']/60:.2f} 分钟。先验全计划估计 {prof['estimated_wall_seconds']/60:.2f} 分钟。"
    )
    pend = lock["development"]["Pendulum"]
    pendtext = (
        f"SB3 Gaussian PPO 的冻结最低门槛为首尾平均回报提升 {C['pendulum']['minimum_gain']}。"
        + (
            f"在 {pend['budget']:,} 交互下，三种子的平均提升为 {pend['stages'][-1]['mean_gain']:.2f}。"
            if pend.get("stages") and pend["stages"][-1].get("mean_gain") is not None
            else ""
        )
        + " 判据仅用于校准标准管线，v3.1 未开展 Pendulum 生成策略正式排名。"
    )
    history = old_e_difference()
    historical = (
        f"v3 的 T2 上 E 对 terminal、global_1、FPO 的探索性 AUC 差分别为 "
        f"{history[TERMINAL]:+.3f}、{history[GLOBAL]:+.3f}、{history[FPO]:+.3f}。"
        "v3.1 使用全新 seed、状态 RNG 和评价池独立复核。"
    )
    verdict = table(
        ["判断", "状态"],
        [(k, decision[k]) for k in ("A", "E", "Pendulum", "novelty", "GPU")],
    )
    primary = paired_table(pairs)
    path_info = f"[冻结协议]({DATA}protocol_lock.json) · [逐种子数据]({DATA}per_seed_results.csv) · [配对统计]({DATA}paired_comparisons.json) · [失败及未运行]({DATA}failed_or_not_run.csv)"
    (REPORT / "RESULTS.md").write_text(
        "\n\n".join(
            [
                "# v3.1 实际结果",
                head,
                historical,
                "## 正式配对统计",
                "训练种子为配对单位。95% CI 为边际配对 t 区间。Holm 在每个冻结阶段的端点和对照中校正。胜场严格大于零。不同任务的回报各自报告。",
                primary,
                "## 等时间定义",
                "60 秒主 AUC 在上一次可用评价结果到下一次完成评价之间使用左端值。最终回报和成功率使用截止前最后已完成更新的 actor 和较大的固定评价池。越过截止点的更新被回退。预热恢复初始训练状态，初始化、BC、评估和端到端时间各自记录。",
                run_table(
                    [
                        r
                        for r in totals
                        if r["stage"]
                        in ("confirm_e", "time_e", "confirm_a", "pendulum")
                    ]
                ),
                "## A 开发信号",
                devtext,
                run_table([r for r in totals if r["stage"] in ("critic", "radius")]),
                "## Pendulum 参照",
                pendtext,
                f"[曲线](learning_curves.png) · [曲线数据]({DATA}learning_curves.csv) · [耗时]({DATA}timing.json)",
                path_info,
            ]
        )
        + "\n"
    )
    (REPORT / "MECHANISM_SEPARATION.md").write_text(
        "\n\n".join(
            [
                "# A 的机制分离",
                "用同一旧参数、采样批、M=4 IID 条件 U bank 和 posterior-averaged surrogate。F_X 逐候选计算 score 外积后再平均，F_M 先对每个样本的候选 score 平均再取外积。六维解析模型用同 damping 的直接线性求解。",
                "LinearContext 的真实回报由均匀 context 二阶矩得出。LinearSequence 用 24 步线性 Gaussian 传播和解析价值二次型，按旧策略折扣占用分布积分 KL。更新梯度的参考为总体回报的精确导数。独立测试重新实现了 NumPy 增广二阶矩，并用多元 Normal 密度和有限差分核对 score、KL 与梯度。",
                "raw 为原约束选出的回退步。匹配实验沿同一预条件方向事后缩放至精确 Y-KL 0.01，用于区分方向与步长。该实验使用解析回报；实际在线策略通常无法调用它。六个方法各报告三组冻结批的平均值。",
                mechtext,
                table(
                    [
                        "任务",
                        "比较",
                        "方法",
                        "真实回报增益",
                        "执行 KL",
                        "U KL",
                        "联合 X KL",
                        "梯度相对误差",
                        "方向与总体梯度 cosine",
                        "回退",
                        "更新毫秒",
                    ],
                    [
                        (
                            r["task"],
                            r["comparison"],
                            r["method"],
                            num(r["reward_gain"], 6),
                            num(r["KL_Y"], 6),
                            num(r["KL_U"], 6),
                            num(r["KL_X"], 6),
                            num(r["gradient_relative_error"]),
                            num(r["direction_cosine_to_pop_gradient"]),
                            num(r["backtracks"], 2),
                            num(1000 * r["update_seconds"], 2),
                        )
                        for r in mech
                    ],
                ),
                "## 神经独立样本",
                "同一冻住的短预训练策略与 critic 产生优化批和四个独立批。真实任务交互和 posterior 生成秒数单列。梯度/ratio 的条件量为 U，独立块的标准误只刻画 Monte Carlo 不确定性。FM/FX 方向投影按 n=32、64、128、256、512 的独立样本块汇总。",
                "\n".join(diags),
                "以下偏差比较各样本块与同种子同方向的 512 样本汇总值。512 行按定义为零。",
                table(
                    [
                        "任务",
                        "方法",
                        "样本量",
                        "块数",
                        "FX 平均绝对相对偏差",
                        "FM 平均绝对相对偏差",
                    ],
                    [
                        (
                            r["task"],
                            r["method"],
                            r["n"],
                            r["block_count"],
                            num(100 * r["FX_mean_relative_abs_deviation"], 1) + "%"
                            if r["FX_mean_relative_abs_deviation"] is not None
                            else "—",
                            num(100 * r["FM_mean_relative_abs_deviation"], 1) + "%"
                            if r["FM_mean_relative_abs_deviation"] is not None
                            else "—",
                        )
                        for r in stability
                    ],
                ),
                "## 代价和 critic 归因",
                "v3 的 A3 Fisher/CG 占 T1/T2 总在线时间 81.2%/79.6%，posterior 与 setup 为 8.8%/8.1%，线搜索接受率均为 100%。"
                "v3.1 的对齐 critic 用两轮 64 样本 minibatch、0.5 MSE 系数、0.001 Adam 和 1.0 梯度范数裁剪。"
                "critic 消融严格限定半径 0.02。对齐方案预先确定，三个半径同三个 PPO 学习率有相同的开发候选数与种子数。",
                table(
                    ["任务", "方法", "对齐减原版的开发 AUC", "配对胜场"],
                    [
                        (t, m, num(d, 5), f"{w}/{n}")
                        for t, m, d, w, n in critic_deltas(rows)
                    ],
                ),
                table(
                    [
                        "任务",
                        "方法",
                        "critic",
                        "每更新 critic 步数",
                        "Fisher/CG 占比",
                        "posterior/setup 占比",
                        "线搜索接受率",
                    ],
                    [
                        (
                            r["task"],
                            r["method"],
                            r["critic"],
                            num(r["critic_steps_per_update"], 2),
                            f"{r['metric_fraction']:.1%}",
                            f"{r['setup_and_posterior_fraction']:.1%}",
                            f"{r['line_search_accepted_per_update']:.1%}",
                        )
                        for r in cost
                    ],
                ),
                f"[逐批方向与数值]({DATA}mechanism.json) · [独立样本及费用]({DATA}independent_diagnostics.json) · [每步成本]({DATA}cost_breakdown.csv) · [有限批 metric]({DATA}metric_stability.csv)",
            ]
        )
        + "\n"
    )
    (REPORT / "RESEARCH_DECISION.md").write_text(
        "\n\n".join(
            [
                "# v3.1 研究决策",
                verdict,
                "## 局部机制",
                mechtext,
                "## A 的学习证据",
                "开发筛选只确定是否允许确认。未越过便宜对照门槛时，停止当前 A 的扩展。阶段内用同候选 A2 控制约束形式，并保留 A1 和任务相关强论文对照。",
                devtext,
                "## E 独立复核",
                "等交互与严格时间是两个独立预注册比较族。只有在原协议下获得的配对证据才支持学习与计算优势。",
                primary,
                "## Pendulum",
                pendtext,
                "## 晋级",
                "GPU 保持 NO_GO。停止增加当前 A 的后验候选和半径搜索。若重设计 A，先在同执行 KL 下比较更低成本的 score 几何近似，再以终端 PPO 的实际训练秒数复核。E 保留为可独立评估的组件。Pendulum 的标准 Gaussian PPO 继续作为低成本正对照。",
                path_info,
            ]
        )
        + "\n"
    )
    (REPORT / "REVIEW_SUMMARY.md").write_text(
        "\n\n".join(
            [
                "# CPU gate v3.1 审查摘要",
                head,
                verdict,
                mechtext,
                pendtext,
                "## 独立确认的 AUC",
                paired_table([r for r in pairs if r["endpoint"].endswith("auc")]),
                "## 审查入口",
                "[机制分离](MECHANISM_SEPARATION.md) · [实测结果](RESULTS.md) · [新颖性](NOVELTY_AUDIT.md) · [研究决策](RESEARCH_DECISION.md)",
                path_info,
            ]
        )
        + "\n"
    )
    print(head)
    print(verdict)
