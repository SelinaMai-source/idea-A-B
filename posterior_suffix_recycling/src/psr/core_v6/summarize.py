"""Rebuild tables for the real trials from recorded seed-level evidence."""

import csv
import gzip
import hashlib
import json
from itertools import combinations, product

import numpy as np
from scipy.stats import t as student

from psr.utils import ROOT, sha256

from .common import OUT, read, write


def csv_rows(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def mean(v):
    return float(np.mean(v))


def calibration_tables():
    d = read("calibration_cpu.json")
    flat, episodes = [], []
    for row in d["rows"]:
        key = {
            k: row[k]
            for k in (
                "mode",
                "seed",
                "step",
                "mean_success",
                "worst_task_success",
                "train_s_cumulative",
            )
        }
        flat.append({**key, **{task: val for task, val in row["task_success"].items()}})
        episodes.extend(
            {"mode": row["mode"], "seed": row["seed"], "step": row["step"], **e}
            for e in row["episodes"]
        )
    csv_rows("calibration_by_seed.csv", flat)
    csv_rows("calibration_episodes.csv", episodes)
    report = {"run_id": d["run_id"], "complete": d["complete"], "groups": []}
    for mode, step in sorted({(r["mode"], r["step"]) for r in d["rows"]}):
        group = [r for r in d["rows"] if (r["mode"], r["step"]) == (mode, step)]
        phase = {}
        for item in group:
            for e in item["episodes"]:
                name = e["approx_stage"]
                phase[name] = phase.get(name, 0) + 1
        report["groups"].append(
            {
                "mode": mode,
                "step": step,
                "seeds": [r["seed"] for r in group],
                "task_mean_success": {
                    task: mean([r["task_success"][task] for r in group])
                    for task in group[0]["task_success"]
                },
                "mean_success": mean([r["mean_success"] for r in group]),
                "stage_counts": phase,
            }
        )
    write("calibration_summary.json", report)


def r0_tables():
    d = read("r0_comparison_cpu.json")
    tables, episodes, selections, costs = [], [], [], []
    by_method = {}
    frozen_anchor = []
    for seedrun in d["seeds"]:
        seed = seedrun["seed"]
        if not seedrun["complete"]:
            continue
        frozen_anchor.append(
            {
                "seed": seed,
                "success": seedrun["common_development_evaluation"]["mean_success"],
            }
        )
        for r in seedrun["methods"]:
            method = r["method"]
            first = r["first_K_development"]
            base = {"seed": seed, "method": method}
            for kind, records in (
                ("time_trace", r["dev_checkpoint_trace"]),
                ("equal_first_K", [first] if first else []),
            ):
                for entry in records:
                    episodes.extend(
                        {
                            **base,
                            "kind": kind,
                            "step": entry["steps"],
                            "available_s": entry["available_s"],
                            **e,
                        }
                        for e in entry["episodes"]
                    )
            row = {
                **base,
                "budget_s": r["budget_s"],
                "actual_wall_s": r["actual_wall_s"],
                "public_dev_evaluation_s": r["public_dev_evaluation_s"],
                "final_success": r["fixed_total_time_success"],
                "time_grid_auc": r["time_grid_auc"],
                "first_K_success": first["mean_success"] if first else None,
                "updates": r["training_steps"],
                "probe_episodes_completed": r["counts"].get(
                    "probe_episodes_completed", 0
                ),
                "worst_task_success": r["worst_task_success"],
                **r["task_success"],
            }
            tables.append(row)
            by_method.setdefault(method, {})[seed] = row
            costs.append(
                {
                    **base,
                    "all_algorithm_s": r["actual_wall_s"],
                    "public_dev_eval_s": r["public_dev_evaluation_s"],
                    "method_end_to_end_s": r["method_end_to_end_s"],
                    **r["costs"],
                    **{f"count_{k}": v for k, v in r["counts"].items()},
                }
            )
            for i, rec in enumerate(r["decisions"]):
                w = rec["proposed_and_executed_mixture"]
                selections.append(
                    {
                        **base,
                        "round": i + 1,
                        "start_s": rec["start_s"],
                        "selection_end_s": rec["selection_end_s"],
                        "available_s": rec.get("available_s"),
                        "executed_completed_K": rec["accepted_main_block"],
                        "mixture_0": w[0],
                        "mixture_1": w[1],
                        "mixture_2": w[2],
                        "selection_label": rec["selection"].get("chosen", method),
                        "selection_stop": rec["selection"].get("timeout"),
                    }
                )
    for name, rows in (
        ("r0_per_seed.csv", tables),
        ("r0_dev_episodes.csv", episodes),
        ("r0_actual_decisions.csv", selections),
        ("r0_cost_ledger.csv", costs),
    ):
        csv_rows(name, rows)
    agg = {}
    for name, history in by_method.items():
        rows = list(history.values())
        stats = {
            k: mean([r[k] for r in rows if r[k] is not None])
            for k in (
                "final_success",
                "time_grid_auc",
                "first_K_success",
                "updates",
                "probe_episodes_completed",
            )
            if any(r[k] is not None for r in rows)
        }
        agg[name] = {"seeds": list(history), **stats}
    paired = []
    for (a, b), metric in product(
        combinations(by_method, 2),
        ("final_success", "time_grid_auc", "first_K_success"),
    ):
        aa, bb = by_method[a], by_method[b]
        seeds = [
            s
            for s in sorted(aa.keys() & bb.keys())
            if aa[s][metric] is not None and bb[s][metric] is not None
        ]
        if not seeds:
            continue
        diffs = np.array([aa[s][metric] - bb[s][metric] for s in seeds])
        count = len(seeds)
        std = float(diffs.std(ddof=1)) if count > 1 else None
        lo = hi = None
        if count > 1:
            half = float(student.ppf(0.975, count - 1) * std / np.sqrt(count))
            lo, hi = float(diffs.mean() - half), float(diffs.mean() + half)
        paired.append(
            {
                "a": a,
                "b": b,
                "metric": metric,
                "seeds": seeds,
                "diff": diffs.tolist(),
                "mean": mean(diffs),
                "sd": std,
                "paired_exploratory_ci95": [lo, hi] if lo is not None else None,
                "nominal_pairs_for_5pp_if_same_sd": int(
                    np.ceil(((1.96 + 0.84) * std / 0.05) ** 2)
                )
                if std
                else None,
            }
        )
    write(
        "r0_summary.json",
        {
            "run_id": d["run_id"],
            "status": d["status"],
            "learner": d["learner"],
            "mean": agg,
            "seed_paired_descriptive_comparisons": paired,
            "frozen_anchor_no_updates_diagnostic": frozen_anchor,
            "calibration_and_final_bank_used_for_method_evaluation": False,
        },
    )


def oracle_tables():
    with gzip.open(OUT / "oracle_raw.json.gz", "rt") as f:
        raw = json.load(f)
    with gzip.open(OUT / "oracle_sampling_audit.json.gz", "rt") as f:
        probes = json.load(f)
    pre = read("oracle_pre_run_data_manifest.json")
    design = read("oracle_design.json")
    if pre["run_id"] != design["run_id"]:
        raise ValueError("Oracle pre-run data manifest and runtime design disagree")
    for system in design["systems"]:
        for key, expected in pre["hashes_by_condition"][system["system"]].items():
            found = hashlib.sha256(
                np.asarray(system[key], dtype="<f8").tobytes()
            ).hexdigest()
            if found != expected:
                raise ValueError(
                    f"Oracle materialized data hash changed for {system['system']}/{key}"
                )
    max_error = max(
        item["mean_l2_error"] for case in probes for item in case["refreshes"]
    )
    if max_error >= 1e-10:
        raise ValueError("Oracle conditional gradient mean check exceeds tolerance")
    aggs, matrices = [], []
    for axis in ("equal_updates", "wall", "full_batch_reference"):
        for system, method in sorted({(r["system"], r["method"]) for r in raw[axis]}):
            rs = [
                r for r in raw[axis] if (r["system"], r["method"]) == (system, method)
            ]
            ms = [
                f
                for p in probes
                if (p["axis"], p["system"], p["method"]) == (axis, system, method)
                for f in p["refreshes"]
            ]
            initial = [
                f
                for p in probes
                if (p["axis"], p["system"], p["method"]) == (axis, system, method)
                for f in p["refreshes"]
                if f["step"] == 0
            ]
            cov = np.mean([event["covariance"] for event in initial], axis=0)
            eig, vec = np.linalg.eigh(np.asarray(initial[0]["M"]))
            root = (vec * np.sqrt(np.maximum(eig, 0))) @ vec.T
            weighted = root @ cov @ root
            np.testing.assert_allclose(
                np.trace(weighted),
                mean([f["metric_variance"] for f in initial]),
                atol=1e-10,
            )
            matrices.append(
                {
                    "axis": axis,
                    "system": system,
                    "method": method,
                    "ordinary": cov.tolist(),
                    "M_weighted": weighted.tolist(),
                }
            )
            aggs.append(
                {
                    "axis": axis,
                    "system": system,
                    "method": method,
                    "seeds": len(rs),
                    **{
                        k: mean([r[k] for r in rs])
                        for k in (
                            "auc_cost",
                            "final_cost",
                            "failure_rate",
                            "total_wall_s",
                            "updates",
                            "unique_examples_seen",
                            "evaluation_s",
                        )
                    },
                    **{
                        k: mean([r["costs"][k] for r in rs])
                        for k in ("metric_s", "refresh_s", "update_s")
                    },
                    "mean_grad_error_max": max(f["mean_l2_error"] for f in ms),
                    "max_is_weight": max(f["max_correction"] for f in ms),
                    "mean_ordinary_variance_at_real_refresh": mean(
                        [f["euclidean_variance"] for f in ms]
                    ),
                    "mean_metric_variance_at_real_refresh": mean(
                        [f["metric_variance"] for f in ms]
                    ),
                    "common_initial_ordinary_variance": mean(
                        [f["euclidean_variance"] for f in initial]
                    ),
                    "common_initial_metric_variance": mean(
                        [f["metric_variance"] for f in initial]
                    ),
                }
            )
    csv_rows("oracle_comparison_table.csv", aggs)
    paired, gate = raw.get("paired", []), raw.get("gate", {})
    if raw["status"] == "COMPLETE":
        from .oracle import differences

        paired, gate = differences(raw["equal_updates"], raw["wall"])
        if paired != raw["paired"] or gate != raw["gate"]:
            raise ValueError(
                "Oracle screening decision changed when rebuilt from actual runs"
            )
    write(
        "oracle_gate.json",
        {
            "run_id": raw["run_id"],
            "status": raw["status"],
            "gate": gate,
            "paired": paired,
        },
    )
    write(
        "oracle_summary.json",
        {
            "run_id": raw["run_id"],
            "scope": "oracle non-robot exploratory",
            "status": raw["status"],
            "counts": {
                axis: len(raw[axis])
                for axis in ("equal_updates", "wall", "full_batch_reference")
            },
            "aggregate": aggs,
            "initial_covariance_matrices": matrices,
            "paired": paired,
            "gate": gate,
        },
    )


def summarize():
    if (OUT / "calibration_cpu.json").exists():
        calibration_tables()
    if (OUT / "r0_comparison_cpu.json").exists():
        r0_tables()
        from .figures import render_learning_curves

        render_learning_curves()
    if (OUT / "oracle_sampling_audit.json.gz").exists():
        oracle_tables()
    files = {
        str(p.relative_to(ROOT)): sha256(p)
        for p in sorted(OUT.rglob("*"))
        if p.is_file()
        and p.name != "DELIVERY_INDEX.json"
        and not p.name.endswith(".tmp")
    }
    write("DELIVERY_INDEX.json", {"result_sha256": files})
