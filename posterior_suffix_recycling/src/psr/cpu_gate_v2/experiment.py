"""Staged experiment matrix registered before held-out evaluation."""

import csv
from dataclasses import asdict
import json
import math
import multiprocessing
import os
from statistics import mean
import time

import numpy as np

from psr.cpu_gate.common import FULL, TERMINAL, digest, write_csv
from psr.utils import json_write, sha256

from .components import METHODS, shared_pool
from .runner import (
    BENCHMARK,
    C,
    CORE,
    E,
    F,
    G,
    NATIVE,
    OUT,
    PROTOCOL,
    Run,
    configure_cpu,
    machine,
    run,
    source_hash,
)

TASKS = ("T1", "T2")
TASK_PRIMARY = {"T1": "reward", "T2": "discounted_return"}
T1_CONTROLS = [TERMINAL, "global_0.15", "global_1", "action_1", "guide_full", *NATIVE]
T2_CONTROLS = [TERMINAL, "global_0.15", "global_1", "guide_full", "fpo_adapted", G]


def load(name):
    return json.loads((OUT / name).read_text())


def csv_rows(name):
    with (OUT / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def auc(curve, metric, axis, budget):
    xs = np.array([r[axis] for r in curve])
    ys = np.array([r[metric] for r in curve])
    if len(xs) < 2 or xs[-1] < budget:
        return None
    # Time runs may finish just after the common cutoff. Use a bracketed
    # interpolation only for AUC and retain the actual boundary final metric.
    before_end = xs < budget
    return float(
        np.trapz(
            np.r_[ys[before_end], np.interp(budget, xs, ys)],
            np.r_[xs[before_end], budget],
        )
        / budget
    )


def metrics(record):
    spec = record["run"]
    task, curve = spec["task"], record["curve"]
    name = TASK_PRIMARY[task]
    by_time = bool(spec["time_budget"])
    axis = "training_seconds" if by_time else "step"
    budget = spec["time_budget"] if by_time else spec["budget"]
    primary = auc(curve, name, axis, budget)
    if task == "T1" and primary is not None:
        primary *= -1
    label = "regret_auc" if task == "T1" else "return_auc"
    target = C["T1_target_reward"] if task == "T1" else C["T2_target_success"]
    crossing = next(
        (r for r in curve if r["reward" if task == "T1" else "success"] >= target), None
    )
    diag = record["diagnostics"]
    training = record["training_seconds"]
    return dict(
        id=record["id"],
        fingerprint=record["fingerprint"],
        **{k: v for k, v in spec.items() if k != "component"},
        status=record["status"],
        failure=record["failure"],
        initial=curve[0][name],
        final=curve[-1][name],
        improvement=curve[-1][name] - curve[0][name],
        final_regret=-curve[-1][name] if task == "T1" else None,
        primary_auc=primary,
        primary_metric=("time_" if by_time else "") + label,
        final_success=curve[-1].get("success"),
        success_auc=auc(curve, "success", axis, budget) if task == "T2" else None,
        target=target,
        target_reached=crossing is not None,
        interactions_to_target=crossing["step"] if crossing is not None else None,
        train_seconds_to_target=crossing["training_seconds"]
        if crossing is not None
        else None,
        **{
            k: record[k]
            for k in [
                "interactions",
                "primitive_steps",
                "context_queries",
                "updates",
                "optimizer_steps",
                "training_seconds",
                "rollout_seconds",
                "evaluation_seconds",
                "end_to_end_seconds",
                "peak_rss_mb",
                "time_overshoot",
            ]
        },
        **{
            k: diag.get(k, [0])[0]
            for k in [
                "posterior_seconds",
                "guide_seconds",
                "density_seconds",
                "old_density_seconds",
                "backward_seconds",
                "calibration_seconds",
                "jacobian_seconds",
                "factorization_seconds",
                "mean_vjp_seconds",
                "draw_seconds",
                "proposal_score_seconds",
            ]
        },
        guide_fraction=diag.get("guide_seconds", [0])[0] / max(training, 1e-12),
        posterior_fraction=diag.get("posterior_seconds", [0])[0] / max(training, 1e-12),
    )


def objective(row):
    return row["primary_auc"] * (1 if row["task"] == "T1" else -1)


def unique(names):
    return list(dict.fromkeys(names))


def mechanism_selection():
    records = csv_rows("component_screen.csv")
    selected = {}
    for task in TASKS:
        case = "bc" if task == "T1" else "random"
        rows = {
            r["method"]: r
            for r in records
            if r["task"] == task and r["case"] == case and int(r["K"]) == 2
        }
        terminal = float(rows[TERMINAL]["gradient_trace_cov"])
        full = float(rows["guide_full"]["gradient_trace_cov"])
        global_var = float(rows["global_1"]["gradient_trace_cov"])
        guide_cost = float(rows["guide_full"]["guide_seconds"])
        diagnostics = {}
        for method in E + F + [G]:
            row = rows[method]
            variance = float(row["gradient_trace_cov"])
            costs = row.get("guide_seconds")
            gain = (terminal - variance) / terminal
            retention = (terminal - variance) / max(terminal - full, 1e-12)
            cost_gain = 1 - float(costs or 0) / guide_cost
            diagnostics[method] = dict(
                relative_variance_gain=gain,
                gain_retained_vs_full=retention,
                guide_cost_reduction=cost_gain,
                guide_engineering_gate=retention >= 0.8 and cost_gain >= 0.5,
                wins_variance_vs_global1=variance < global_var,
                posterior_weight=float(row.get("anchor_weight") or 0),
                ratio_rmse=float(row["ratio_rmse"]),
                cost=float(row["total_probe_seconds"]),
            )
        E_short = sorted(
            E,
            key=lambda m: (
                not diagnostics[m]["guide_engineering_gate"],
                -diagnostics[m]["relative_variance_gain"],
                diagnostics[m]["cost"],
            ),
        )[:2]
        F_short = max(F, key=lambda m: diagnostics[m]["relative_variance_gain"])
        selected[task] = dict(E=E_short, F=F_short, evidence=diagnostics)
    json_write(OUT / "mechanism_selection.json", selected)
    return selected


PARALLEL_STAGES = {"develop", "combo", "confirm", "hk"}


def fixed_workers():
    return max(1, int(os.environ.get("PSR_FIXED_WORKERS", "1")))


def run_item(item):
    index, spec, deadline = item
    if time.time() >= deadline:
        raise TimeoutError(f"CPU hard limit reached before {spec.label}")
    start = time.perf_counter()
    result = run(spec)
    row = metrics(result)
    print(
        f"{spec.stage} {spec.task}/{spec.protocol} {spec.method} {spec.seed} "
        f"{spec.schedule} {spec.lr:g} {row['status']} {row['primary_auc']} "
        f"train={row['training_seconds']:.3f}s call={time.perf_counter()-start:.3f}s",
        flush=True,
    )
    if result["status"] == "INCOMPLETE":
        raise InterruptedError(f"Saved at update boundary: {result['id']}")
    return index, row


def run_matrix(specs, deadline):
    jobs = [(i, spec, deadline) for i, spec in enumerate(specs)]
    workers = fixed_workers() if specs and specs[0].stage in PARALLEL_STAGES else 1
    if workers == 1:
        return [run_item(item)[1] for item in jobs]
    # Time-matched blocks and budget-setting probes never use this pool.
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(workers, initializer=configure_cpu) as pool:
        indexed = list(pool.imap_unordered(run_item, jobs, chunksize=1))
    return [row for _, row in sorted(indexed)]


def develop(selection, deadline):
    specs = []
    for task in TASKS:
        novel = selection[task]["E"] + [selection[task]["F"], G]
        methods = unique(
            [*CORE, "action_1", FULL, "global_0.15", *novel]
            + (list(NATIVE) if task == "T1" else [])
        )
        for method in methods:
            secondary = method in (FULL, "global_0.15")
            schedules = (
                ["constant", "linear"]
                if method in CORE + novel + ["action_1"]
                else ["constant"]
            )
            rates = [0.0003] if secondary else C["learning_rates"]
            for schedule in schedules:
                for lr in rates:
                    for seed in C["development_seeds"]:
                        specs.append(
                            Run(
                                task,
                                method,
                                seed,
                                lr,
                                schedule,
                                "develop",
                                "B",
                                C["development_budget"],
                            )
                        )
        specs.extend(
            Run(
                task,
                "fpo_adapted",
                seed,
                lr,
                "linear",
                "develop",
                "A",
                C["development_budget"],
            )
            for lr in C["learning_rates"]
            for seed in C["development_seeds"]
        )
    return run_matrix(specs, deadline)


def best_settings(rows):
    settings = {}
    for task in TASKS:
        methods = unique(row["method"] for row in rows if row["task"] == task)
        settings[task] = {}
        for method in methods:
            grouped = {}
            for row in rows:
                if row["task"] == task and row["method"] == method:
                    schedule = (
                        f"paper_{row['schedule']}"
                        if row["protocol"] == "A"
                        else row["schedule"]
                    )
                    grouped.setdefault(schedule, {}).setdefault(row["lr"], []).append(
                        row
                    )
            settings[task][method] = {}
            for schedule, candidates in grouped.items():
                valid = [
                    (lr, r)
                    for lr, r in candidates.items()
                    if len(r) == len(C["development_seeds"])
                    and all(x["status"] == "COMPLETE" for x in r)
                ]
                if valid:
                    lr, group = min(
                        valid, key=lambda pair: (mean(map(objective, pair[1])), pair[0])
                    )
                    settings[task][method][schedule] = dict(
                        lr=lr,
                        auc=mean(x["primary_auc"] for x in group),
                        seconds=mean(x["training_seconds"] for x in group),
                    )
    return settings


def native_setting(method, settings):
    schedule = NATIVE[method]
    key = f"paper_{schedule}" if f"paper_{schedule}" in settings else schedule
    return dict(schedule=schedule, **settings[key])


def pick(task, method, settings, protocol):
    group = settings[task][method]
    if protocol == "B":
        schedule = "linear" if "linear" in group else "constant"
        return dict(schedule=schedule, **group[schedule])
    if method in NATIVE:
        return native_setting(method, group)
    schedule = min(group, key=lambda s: group[s]["auc"] * (1 if task == "T1" else -1))
    return dict(schedule=schedule, **group[schedule])


def combination_design(task, selection, settings):
    shared = selection[task]["E"][0]
    prior = selection[task]["F"]
    evidence = selection[task]["evidence"]
    supports_prior = (
        evidence[prior]["relative_variance_gain"] >= 0.03
        and evidence[prior]["posterior_weight"] <= 0.95
    )
    share_up = (
        evidence[shared]["relative_variance_gain"] >= 0.08
        and evidence[shared]["guide_cost_reduction"] >= 0.5
    )
    g_auc = pick(task, G, settings, "B")["auc"]
    raw_auc = pick(task, TERMINAL, settings, "B")["auc"]
    supports_g = evidence[G]["relative_variance_gain"] >= 0.03 and (
        (g_auc - raw_auc) * (1 if task == "T2" else -1) > 0
    )
    ef_prior = "prior_pool_M4"
    ef_supports_prior = (
        evidence[ef_prior]["relative_variance_gain"] >= 0.03
        and evidence[ef_prior]["posterior_weight"] <= 0.95
    )
    ef = share_up and (
        ef_supports_prior
        or evidence[ef_prior]["posterior_weight"] > 0.75
        and evidence[shared]["wins_variance_vs_global1"]
    )
    # EF uses M4 for the shared-MH and prior-pool controls. If M8 won the short
    # screen, run the M4 constituent in the same paired combination block.
    return [
        ("EF", shared, ef_prior, asdict(shared_pool(METHODS[shared], 4)), ef),
        (
            "GF",
            G,
            prior,
            asdict(METHODS[f"effect_pool_M{METHODS[prior].M}"]),
            supports_prior and supports_g,
        ),
    ]


def combinations(selection, settings, development, deadline):
    measured, decisions, proposals = [], [], {}
    for task in TASKS:
        for combo, a, b, cfg, eligible in combination_design(task, selection, settings):
            name = combo.lower()
            row = dict(
                task=task,
                combination=combo,
                constituent_a=a,
                constituent_b=b,
                M=cfg["M"],
            )
            if not eligible:
                decisions.append(
                    dict(
                        row,
                        status="GATED",
                        reason="Independent mechanism or learning gate unmet",
                    )
                )
                continue
            proposals[name, task] = cfg
            args = pick(task, a, settings, "B")
            new_specs = [
                Run(
                    task,
                    name,
                    seed,
                    args["lr"],
                    args["schedule"],
                    "combo",
                    "B",
                    C["development_budget"],
                    component=cfg,
                )
                for seed in C["development_seeds"]
            ]
            if b not in settings[task]:
                new_specs.extend(
                    Run(
                        task,
                        b,
                        seed,
                        args["lr"],
                        args["schedule"],
                        "combo",
                        "B",
                        C["development_budget"],
                    )
                    for seed in C["development_seeds"]
                )
            trial = run_matrix(new_specs, deadline)
            measured.extend(trial)
            by_method = {}
            for m in (a, b, name):
                settings_m = (
                    pick(task, m, settings, "B") if m in settings[task] else args
                )
                by_method[m] = {
                    r["seed"]: r
                    for r in development + trial
                    if r["task"] == task
                    and r["method"] == m
                    and r["status"] == "COMPLETE"
                    and r["lr"] == settings_m["lr"]
                    and r["schedule"] == settings_m["schedule"]
                }
            if any(
                len(group) != len(C["development_seeds"])
                for group in by_method.values()
            ):
                decisions.append(
                    dict(row, status="INCOMPLETE", reason="Incomplete paired blocks")
                )
                continue
            best = min(
                (a, b), key=lambda m: mean(map(objective, by_method[m].values()))
            )
            paired = [
                objective(by_method[best][s]) - objective(by_method[name][s])
                for s in C["development_seeds"]
            ]
            best_auc = mean(r["primary_auc"] for r in by_method[best].values())
            combo_auc = mean(r["primary_auc"] for r in by_method[name].values())
            time_ratio = mean(
                r["training_seconds"] for r in by_method[name].values()
            ) / mean(r["training_seconds"] for r in by_method[best].values())
            gain = mean(paired) / max(abs(best_auc), 1e-12)
            accepted = (
                gain >= C["combination_min_relative_gain"]
                and sum(x > 0 for x in paired) >= 4
                and time_ratio <= 1.5
            )
            decisions.append(
                dict(
                    row,
                    best_singleton=best,
                    best_singleton_auc=best_auc,
                    combination_auc=combo_auc,
                    relative_gain=gain,
                    train_time_ratio=time_ratio,
                    paired_wins=sum(x > 0 for x in paired),
                    status="ADVANCE" if accepted else "REJECTED",
                )
            )
            if accepted:
                settings[task][name] = {
                    args["schedule"]: dict(
                        lr=args["lr"],
                        auc=combo_auc,
                        seconds=mean(
                            x["training_seconds"] for x in by_method[name].values()
                        ),
                    )
                }
    write_csv(OUT / "combination_screen.csv", decisions)
    return decisions, proposals


def freeze(selection, settings, combos, proposals, deadline):
    path = OUT / "protocol_lock.json"
    if path.exists():
        lock = load(path.name)
        payload = {key: value for key, value in lock.items() if key != "lock_sha256"}
        if (
            lock["source_sha256"] != source_hash()
            or lock["protocol_sha256"] != sha256(PROTOCOL)
            or lock["selection_code_sha256"] != sha256(__file__)
            or lock["lock_sha256"] != digest(payload)
        ):
            raise ValueError(
                "Held-out protocol lock no longer matches the execution source or protocol"
            )
        return lock
    candidates = {
        task: unique(
            [
                "global_1",
                "guide_full",
                "action_1",
                *selection[task]["E"],
                selection[task]["F"],
                G,
            ]
            + [
                r["combination"].lower()
                for r in combos
                if r["task"] == task and r["status"] == "ADVANCE"
            ]
        )
        for task in TASKS
    }
    top = {
        task: min(
            candidates[task],
            key=lambda m: pick(task, m, settings, "A")["auc"]
            * (1 if task == "T1" else -1),
        )
        for task in TASKS
    }
    champions = unique(list(top.values()))
    eligible = {
        task: unique([*CORE, *[m for m in champions if m in settings[task]]])
        for task in TASKS
    }
    speeds = run_matrix(
        [
            Run(
                task,
                method,
                C["development_seeds"][0],
                args["lr"],
                args["schedule"],
                "throughput",
                "A",
                4096,
                component=proposals.get((method, task)),
            )
            for task in TASKS
            for method in eligible[task]
            for args in [pick(task, method, settings, "A")]
        ],
        deadline,
    )
    write_csv(OUT / "throughput.csv", speeds)
    clocks = {
        task: max(
            2,
            math.ceil(
                2
                * next(
                    r["training_seconds"]
                    for r in speeds
                    if r["task"] == task
                    and r["method"] == "fpo_adapted"
                    and r["status"] == "COMPLETE"
                )
            ),
        )
        for task in TASKS
    }
    configurations = {}
    for task in TASKS:
        paper = T1_CONTROLS if task == "T1" else T2_CONTROLS
        finalists = [m for m in champions if m in settings[task]]
        controlled = unique(
            [TERMINAL, "global_1", "guide_full", "fpo_adapted", G, *finalists]
        )
        configurations[task] = {
            protocol: {
                m: dict(
                    pick(task, m, settings, protocol),
                    component=proposals.get((m, task)),
                )
                for m in methods
            }
            for protocol, methods in [
                ("A", unique([*paper, *finalists])),
                ("B", controlled),
            ]
        }
        # The raw/effect M1 controlled comparison changes only the density.
        configurations[task]["B"][G]["lr"] = configurations[task]["B"][TERMINAL]["lr"]

    lock = dict(
        protocol_sha256=sha256(PROTOCOL),
        source_sha256=source_hash(),
        selection_code_sha256=sha256(__file__),
        benchmark=BENCHMARK,
        settings=C,
        held_out_seeds=C["confirmation_seeds"],
        eval_seed=C["confirmation_eval_seed"],
        eval_pool_seed_scheme="base + episode index; policy base + 10000",
        primary_metrics={"T1": "regret-AUC ↓", "T2": "discounted return-AUC ↑"},
        expected_budget_seconds=sum(
            row["training_seconds"] * C["confirmation_budget"] / row["budget"]
            for row in speeds
        )
        * len(C["confirmation_seeds"]),
        choice_rule="One highest development AUC per task among PSR estimators, maximum two distinct champions",
        protocol_B_schedule="linear across core and selected E/F/G; fixed during development",
        time_schedule_basis="elapsed training seconds; linear reaches zero at common cutoff",
        time_budget_rule="ceil FPO development 8192-equivalent train seconds, minimum two; true training",
        fixed_interaction_workers=fixed_workers(),
        time_and_throughput_workers=1,
        time_budget_seconds=clocks,
        time_methods=eligible,
        champions=champions,
        task_champions=top,
        methods=configurations,
        combination_decisions=combos,
        machine=machine(),
        frozen_unix=time.time(),
    )
    lock["lock_sha256"] = digest(lock)
    json_write(path, lock)
    return lock


def confirmations(lock, deadline, stage):
    seed_id = C["confirmation_eval_seed"]
    specs = []
    for task in TASKS:
        for protocol in ("A", "B") if stage == "confirm" else ("A",):
            methods = lock["methods"][task][protocol]
            eligible = methods if stage == "confirm" else lock["time_methods"][task]
            for seed in C["confirmation_seeds"]:
                for method in eligible:
                    args = methods[method]
                    specs.append(
                        Run(
                            task,
                            method,
                            seed,
                            args["lr"],
                            args["schedule"],
                            stage,
                            protocol,
                            C["confirmation_budget"],
                            time_budget=lock["time_budget_seconds"][task]
                            if stage == "time"
                            else 0.0,
                            eval_seed=seed_id,
                            component=args.get("component"),
                        )
                    )
    return run_matrix(specs, deadline)


def sensitivity(lock, deadline):
    specs = []
    for task in TASKS:
        methods = lock["methods"][task]["B"]
        for K in (1, 2, 4):
            for method in unique(
                [TERMINAL, "global_1", "fpo_adapted", *lock["champions"]]
            ):
                if method not in methods:
                    continue
                args = methods[method]
                for seed in C["development_seeds"]:
                    specs.append(
                        Run(
                            task,
                            method,
                            seed,
                            args["lr"],
                            args["schedule"],
                            "hk",
                            "B",
                            C["development_budget"],
                            K=K,
                            component=args.get("component"),
                        )
                    )
    return run_matrix(specs, deadline)
