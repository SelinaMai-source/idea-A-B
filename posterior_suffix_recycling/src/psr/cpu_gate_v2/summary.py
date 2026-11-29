"""Aggregate every saved run using paired training seeds."""

from collections import Counter, defaultdict
from statistics import mean, stdev

from psr.cpu_gate.common import TERMINAL, write_csv
from psr.cpu_gate.report import compare, holm
from psr.utils import json_write, sha256

from .experiment import csv_rows, load, metrics
from .runner import C, G, OUT, all_results

COMPARE = [
    TERMINAL,
    "global_1",
    "guide_full",
    "dppo_adapted",
    "reinflow_adapted",
    "fpo_adapted",
]


def mean_sd(values):
    values = [v for v in values if v is not None]
    return dict(
        mean=mean(values) if values else None,
        sd=stdev(values) if len(values) > 1 else None,
        n=len(values),
    )


def pairing(left, right, field, sign):
    seeds = sorted(left.keys() & right.keys())
    diffs = [
        dict(
            seed=seed,
            left=left[seed][field],
            right=right[seed][field],
            improvement=sign * (left[seed][field] - right[seed][field]),
        )
        for seed in seeds
    ]
    row = compare([r["improvement"] for r in diffs])
    return dict(
        row,
        by_seed=diffs,
        sd=mean_sd([r["improvement"] for r in diffs])["sd"],
        left=mean_sd([left[s][field] for s in seeds]),
        right=mean_sd([right[s][field] for s in seeds]),
    )


def pairwise(rows, lock):
    groups = defaultdict(dict)
    for r in rows:
        if r["status"] == "COMPLETE" and r["stage"] in ("confirm", "time"):
            groups[r["stage"], r["protocol"], r["task"], r["method"]][r["seed"]] = r
    pairs = []
    for stage in ("confirm", "time"):
        for task in ("T1", "T2"):
            for protocol in ("A", "B") if stage == "confirm" else ("A",):
                registered = (
                    (lock or {}).get("methods", {}).get(task, {}).get(protocol, {})
                )
                subjects = set((lock or {}).get("champions", [])) & registered.keys()
                subjects |= {G, "global_1", "guide_full"} & registered.keys()
                main, exploratory = [], []
                for champ in sorted(subjects):
                    left = groups[stage, protocol, task, champ]
                    for baseline in COMPARE:
                        if baseline not in registered or champ == baseline:
                            continue
                        if (
                            stage == "time"
                            and baseline not in lock["time_methods"][task]
                        ):
                            continue
                        if stage == "time" and champ not in lock["time_methods"][task]:
                            continue
                        right = groups[stage, protocol, task, baseline]
                        primary = pairing(
                            left, right, "primary_auc", -1 if task == "T1" else 1
                        )
                        denominator = primary["right"]["mean"]
                        rel = (
                            primary["mean"] / abs(denominator)
                            if primary["n"] and denominator
                            else None
                        )
                        row = dict(
                            primary,
                            stage=stage,
                            protocol=protocol,
                            task=task,
                            candidate=champ,
                            baseline=baseline,
                            relative_improvement=rel,
                            final_performance=pairing(left, right, "final", 1),
                            family="primary"
                            if champ in lock["champions"]
                            else "diagnostic",
                            final_success=pairing(left, right, "final_success", 1)
                            if task == "T2"
                            else None,
                        )
                        (main if row["family"] == "primary" else exploratory).append(
                            row
                        )
                holm(main)
                holm(exploratory)
                pairs.extend(main + exploratory)
    return pairs


def find_pair(pairs, task, candidate, baseline, stage="confirm", protocol="A"):
    return next(
        (
            r
            for r in pairs
            if (r["stage"], r["protocol"], r["task"], r["candidate"], r["baseline"])
            == (stage, protocol, task, candidate, baseline)
        ),
        None,
    )


def tests_pass():
    names = {
        "linear_correctness.json": lambda v: v["status"] == "PASS",
        "new_component_correctness.json": lambda v: v["status"] == "PASS",
        "cache_regression.json": lambda v: v["status"] == "PASS",
        "sampler_parity.json": lambda v: v["status"] == "PASS",
        "parity.json": lambda v: all(
            x["status"] == "PASSED" for k, x in v.items() if k != "source_sha256"
        ),
        "toy.json": lambda v: bool(v["gradient"]),
        "test_summary.json": lambda v: v["status"] == "PASS",
    }
    checks = {}
    for name, test in names.items():
        checks[name] = test(load(name)) if (OUT / name).exists() else None
    return checks


def verdict(pairs, rows, lock):
    claims = {}

    def claim(key, status, evidence, source):
        claims[key] = dict(status=status, evidence=evidence, source=source)

    tests = tests_pass()
    correct = all(v is True for v in tests.values())
    claim(
        "implementation_correctness",
        "SUPPORTED"
        if correct
        else "FAILED_IMPLEMENTATION"
        if False in tests.values()
        else "INCONCLUSIVE",
        tests,
        "correctness.json",
    )
    mechanism = (
        csv_rows("component_screen.csv")
        if (OUT / "component_screen.csv").exists()
        else []
    )
    bc = {
        (r["method"], int(r["K"])): r
        for r in mechanism
        if r["task"] == "T1" and r["case"] == "bc"
    }
    raw = [TERMINAL, "global_1", "guide_full"]
    variances = {
        m: {K: float(bc[m, K]["gradient_trace_cov"]) for K in (1, 2, 4) if (m, K) in bc}
        for m in raw
    }
    gains = {
        K: 1 - variances["guide_full"][K] / variances[TERMINAL][K]
        for K in (1, 2, 4)
        if K in variances["guide_full"]
    }
    improvement = (
        gains.get(2, 0) >= 0.05
        and gains.get(1, 0) >= 0.05
        and abs(gains.get(4, 1)) < 1e-7
    )
    claim(
        "mechanism_evidence",
        "SUPPORTED" if improvement else "INCONCLUSIVE",
        {
            "guide_full_relative_gradient_variance_reduction": gains,
            "path_KL_is_not_behavior_KL": True,
        },
        "component_screen.csv",
    )
    claim(
        "execution_specific_evidence",
        "SUPPORTED" if improvement else "INCONCLUSIVE",
        {
            "K_to_guide_full_reduction": gains,
            "scope": "raw-suffix mechanism in frozen T1 BC probes",
        },
        "component_screen.csv; hk_sensitivity.csv",
    )
    claim("robot_baseline_superiority", "NOT_TESTED", {}, "manifest.json")
    champ = (lock or {}).get("task_champions", {}).get("T1")
    keys = {
        TERMINAL: "terminal",
        "global_1": "global_1",
        "dppo_adapted": "DPPO",
        "reinflow_adapted": "ReinFlow",
        "fpo_adapted": "FPO",
    }
    n = len(C["confirmation_seeds"])

    def complete(p):
        return p is not None and p["n"] == n

    def better(p, margin=0.0):
        return (
            complete(p)
            and p.get("holm_p", 1) < 0.05
            and p["ci95"][0] > 0
            and p["relative_improvement"] >= margin
        )

    def pair_status(p, margin=0.0):
        if better(p, margin):
            return "SUPPORTED"
        if complete(p) and p["ci95"][1] <= margin * abs(p["right"]["mean"]):
            return "NOT_SUPPORTED"
        return "INCONCLUSIVE"

    for baseline, label in keys.items():
        p = find_pair(pairs, "T1", champ, baseline)
        if champ == baseline:
            claim(
                f"learning_superiority_over_{label}",
                "NOT_SUPPORTED",
                {"candidate_is_baseline": champ},
                "protocol_lock.json",
            )
        else:
            claim(
                f"learning_superiority_over_{label}",
                pair_status(p),
                p,
                "paired_comparisons.json",
            )

    term = find_pair(pairs, "T1", champ, TERMINAL)
    global_p = find_pair(pairs, "T1", champ, "global_1")
    fpo = find_pair(pairs, "T1", champ, "fpo_adapted")
    paper_pairs = [
        find_pair(pairs, "T1", champ, m)
        for m in ("dppo_adapted", "reinflow_adapted", "fpo_adapted")
    ]
    names = ("dppo_adapted", "reinflow_adapted", "fpo_adapted")
    strongest = min(
        (p for p in paper_pairs if complete(p)),
        key=lambda p: p["right"]["mean"],
        default=None,
    )
    baseline_win = bool(
        all(complete(p) for p in paper_pairs)
        and better(strongest, C["T1_practical_gain"])
        and better(term)
        and better(global_p)
    )
    claim(
        "interaction_efficiency",
        "SUPPORTED"
        if baseline_win
        else "NOT_SUPPORTED"
        if pair_status(strongest, C["T1_practical_gain"]) == "NOT_SUPPORTED"
        or pair_status(term) == "NOT_SUPPORTED"
        or pair_status(global_p) == "NOT_SUPPORTED"
        else "INCONCLUSIVE",
        {
            "candidate": champ,
            "strongest_paper": strongest,
            "required_relative_gain": C["T1_practical_gain"],
            "registered_paper_methods": names,
        },
        "paired_comparisons.json",
    )
    cross = find_pair(pairs, "T2", champ, "fpo_adapted")
    if complete(cross):
        margins = C["T2_noninferiority_absolute_auc"], C["T2_noninferiority_success"]
        bounds = cross["ci95"], cross["final_success"]["ci95"]
        cross_status = (
            "SUPPORTED"
            if all(interval[0] > -m for interval, m in zip(bounds, margins))
            else (
                "NOT_SUPPORTED"
                if any(interval[1] < -m for interval, m in zip(bounds, margins))
                else "INCONCLUSIVE"
            )
        )
        evidence = dict(paired=cross, noninferiority_margins=margins)
    else:
        cross_status, evidence = "INCONCLUSIVE", cross
    claim(
        "cross_task_generalization", cross_status, evidence, "paired_comparisons.json"
    )
    time_p = find_pair(pairs, "T1", champ, "fpo_adapted", "time")
    time_base = find_pair(pairs, "T1", champ, TERMINAL, "time")
    compute = better(time_p) and better(time_base)
    claim(
        "compute_efficiency",
        "SUPPORTED"
        if compute
        else "NOT_SUPPORTED"
        if pair_status(time_p) == "NOT_SUPPORTED"
        or pair_status(time_base) == "NOT_SUPPORTED"
        else "INCONCLUSIVE",
        {"FPO": time_p, "terminal": time_base},
        "time_matched_results.csv; paired_comparisons.json",
    )
    claim(
        "novelty_and_research_value",
        "NOT_SUPPORTED" if lock else "INCONCLUSIVE",
        {
            "novelty": "NOT_ESTABLISHED",
            "standard": "execution-specific performance after cost and prior-work comparisons",
        },
        "../../reports/cpu_gate_v2/NOVELTY_AUDIT.md",
    )
    complete_blocks = False
    if lock:
        seen = {
            (r["stage"], r["task"], r["protocol"], r["method"], r["seed"])
            for r in rows
            if r["status"] == "COMPLETE"
        }
        required = {
            (stage, task, protocol, method, seed)
            for stage in ("confirm", "time")
            for task in ("T1", "T2")
            for protocol in lock["methods"][task]
            if protocol == "A" or stage == "confirm"
            for method in lock["methods"][task][protocol]
            if stage == "confirm" or method in lock["time_methods"][task]
            for seed in lock["held_out_seeds"]
        }
        complete_blocks = required <= seen
    if not correct or not complete_blocks:
        decision = "INCONCLUSIVE"
    elif baseline_win and compute and cross_status == "SUPPORTED" and improvement:
        decision = "CONTINUE_CPU_REFINEMENT"  # independent novelty support remains required for GPU
    elif baseline_win:
        decision = "CONTINUE_CPU_REFINEMENT"
    elif (better(term) or better(global_p) or better(fpo)) and not compute:
        decision = "REDESIGN_ESTIMATOR"
    elif (
        complete(time_p)
        and pair_status(strongest, C["T1_practical_gain"]) == "NOT_SUPPORTED"
        and (
            pair_status(time_p) != "SUPPORTED"
            or pair_status(time_base) == "NOT_SUPPORTED"
        )
    ):
        decision = "STOP_CURRENT_PSR_VARIANTS"
    else:
        decision = "INCONCLUSIVE"
    return dict(
        decision=decision,
        global_status="COMPLETE" if complete_blocks else "INCOMPLETE",
        novelty_status="NOT_ESTABLISHED",
        robot_baseline_superiority="NOT_TESTED",
        T1_champion=champ,
        claims=claims,
        analysis_code_sha256=sha256(__file__),
    )


def schedule_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["stage"] in ("develop", "combo"):
            groups[
                row["task"], row["protocol"], row["method"], row["schedule"], row["lr"]
            ].append(row)
    table = []
    for (task, protocol, method, schedule, lr), group in sorted(groups.items()):
        valid = [r for r in group if r["status"] == "COMPLETE"]
        row = dict(
            task=task,
            protocol=protocol,
            method=method,
            schedule=schedule,
            lr=lr,
            attempted=len(group),
            complete=len(valid),
            status="COMPLETE" if len(valid) == len(group) else "INCOMPLETE",
        )
        for metric in (
            "initial",
            "final",
            "improvement",
            "primary_auc",
            "training_seconds",
            "optimizer_steps",
        ):
            stats = mean_sd([r[metric] for r in valid])
            row[metric], row[metric + "_sd"] = stats["mean"], stats["sd"]
        table.append(row)
    return table


def summarize():
    records = all_results()
    rows = [metrics(r) for r in records]
    curves = [
        dict(
            id=r["id"],
            status=r["status"],
            **{k: v for k, v in r["run"].items() if k != "component"},
            **point,
        )
        for r in records
        for point in r["curve"]
    ]
    lock = load("protocol_lock.json") if (OUT / "protocol_lock.json").exists() else None
    write_csv(OUT / "per_seed_results.csv", rows)
    write_csv(OUT / "learning_curves.csv", [r for r in curves if r["stage"] != "time"])
    write_csv(OUT / "schedule_comparison.csv", schedule_summary(rows))
    write_csv(
        OUT / "time_matched_results.csv", [r for r in rows if r["stage"] == "time"]
    )
    write_csv(
        OUT / "time_matched_curves.csv", [r for r in curves if r["stage"] == "time"]
    )
    write_csv(OUT / "hk_sensitivity.csv", [r for r in rows if r["stage"] == "hk"])
    pairs = pairwise(rows, lock)
    json_write(OUT / "paired_comparisons.json", pairs)
    decision = verdict(pairs, rows, lock)
    json_write(OUT / "decision.json", decision)
    checks = tests_pass()
    json_write(
        OUT / "correctness.json",
        dict(
            status="PASS"
            if all(v is True for v in checks.values())
            else "FAILED"
            if False in checks.values()
            else "INCOMPLETE",
            checks=checks,
            count=len(checks),
        ),
    )
    timing = {}
    for stage in sorted({r["stage"] for r in rows}):
        partition = [r for r in rows if r["stage"] == stage]
        timing[stage] = dict(
            runs=len(partition),
            counts=Counter(r["status"] for r in partition),
            **{
                k: sum(r[k] for r in partition)
                for k in [
                    "training_seconds",
                    "evaluation_seconds",
                    "end_to_end_seconds",
                    "guide_seconds",
                    "posterior_seconds",
                    "optimizer_steps",
                    "context_queries",
                    "primitive_steps",
                ]
            },
            peak_rss_mb=max(r["peak_rss_mb"] for r in partition),
        )
    json_write(OUT / "timing.json", timing)
    state = (
        load("learning_execution.json")
        if (OUT / "learning_execution.json").exists()
        else {}
    )
    json_write(
        OUT / "budget.json",
        dict(
            target_seconds=C["cpu_target_seconds"],
            hard_limit_seconds=C["cpu_limit_seconds"],
            actual_learning_wall_seconds=state.get("wall_seconds"),
            total_run_train_seconds=sum(v["training_seconds"] for v in timing.values()),
            total_run_eval_seconds=sum(
                v["evaluation_seconds"] for v in timing.values()
            ),
            total_run_end_to_end_seconds=sum(
                v["end_to_end_seconds"] for v in timing.values()
            ),
            target_interaction_budget=C["confirmation_budget"],
            time_budgets=(lock or {}).get("time_budget_seconds"),
            execution_status=state.get("status", "INCOMPLETE"),
        ),
    )
    failures = [
        dict(
            id=r["id"],
            task=r["task"],
            method=r["method"],
            stage=r["stage"],
            seed=r["seed"],
            status=r["status"],
            reason=r["failure"],
        )
        for r in rows
        if r["status"] != "COMPLETE"
    ]
    if (OUT / "combination_screen.csv").exists():
        failures.extend(
            dict(
                task=r["task"],
                method=r["combination"],
                stage="combo",
                status=r["status"],
                reason=r.get("reason") or "Paired practical or compute gate unmet",
            )
            for r in csv_rows("combination_screen.csv")
            if r["status"] != "ADVANCE"
        )
    linear = (
        load("linear_correctness.json")
        if (OUT / "linear_correctness.json").exists()
        else {}
    )
    if not linear.get("D_triggered"):
        failures.append(
            dict(
                method="D final-prefix bridge",
                stage="headroom",
                status="GATED",
                reason=f"{linear.get('D_qualifying_settings',0)}/2 qualifying analytic scenarios",
            )
        )
    if lock:
        observed = {
            (r["stage"], r["task"], r["protocol"], r["method"], r["seed"]) for r in rows
        }
        for stage in ("confirm", "time"):
            for task, protocols in lock["methods"].items():
                for protocol, methods in protocols.items():
                    if stage == "time" and protocol != "A":
                        continue
                    eligible = (
                        methods if stage == "confirm" else lock["time_methods"][task]
                    )
                    for method in eligible:
                        for seed in lock["held_out_seeds"]:
                            if (stage, task, protocol, method, seed) not in observed:
                                failures.append(
                                    dict(
                                        task=task,
                                        method=method,
                                        stage=stage,
                                        seed=seed,
                                        status="NOT_RUN",
                                        reason=f"Pending protocol {protocol} block",
                                    )
                                )
    failures.append(
        dict(
            method="robot baseline comparison",
            stage="out_of_scope",
            status="NOT_TESTED",
            reason="CPU-only small-task protocol",
        )
    )
    write_csv(OUT / "failed_and_skipped_runs.csv", failures)
    return rows, curves, pairs, decision, lock, timing
