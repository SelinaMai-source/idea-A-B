"""Prepare paired historical inference and a ledger of actual seed experiments."""

import csv
from itertools import combinations

import numpy as np

from psr.utils import ROOT, sha256

from .common import C, OUT, UPSTREAMS, read, source, write
from .selection import outcomes


def mechanism_summary(mechanism):
    arms = mechanism["arms"]
    result = {}
    for proxy in ("one_step_bc_score", "aioli_linear_score", "datamil_linear_score"):
        counts = {
            key: 0
            for key in (
                "agreement",
                "disagreement",
                "proxy_tie",
                "success_tie",
                "both_tie",
            )
        }
        for i, j in combinations(arms, 2):
            d = float(i[proxy] - j[proxy])
            s = float(i["success_rate"] - j["success_rate"])
            if abs(d) <= 1e-10 and s == 0:
                key = "both_tie"
            elif abs(d) <= 1e-10:
                key = "proxy_tie"
            elif s == 0:
                key = "success_tie"
            else:
                key = "agreement" if d * s > 0 else "disagreement"
            counts[key] += 1
        indices = [
            i
            for i, arm in enumerate(arms)
            if abs(arm[proxy] - max(row[proxy] for row in arms)) <= 1e-10
        ]
        counts.update(
            top_proxy_arm_indices_zero_based=indices,
            top_proxy_arm_success=[arms[i]["success_rate"] for i in indices],
        )
        result[proxy] = counts
    uniform = outcomes(arms[-1]["episodes"])
    differences = []
    for arm in arms[:-1]:
        vals = outcomes(arm["episodes"])
        assert vals.keys() == uniform.keys()
        paired = [vals[key] - uniform[key] for key in sorted(vals)]
        differences.append(
            {
                "mixture": arm["mixture"],
                "n_paired_episodes": len(paired),
                "paired_difference": float(np.mean(paired)),
                "paired_wins": paired.count(1),
                "paired_losses": paired.count(-1),
            }
        )
    return {
        "status": "INCONCLUSIVE",
        "new_training_seeds": 1,
        "proxy_pairwise_sign_counts": result,
        "within_one_anchor_mechanism_versus_uniform": differences,
        "top_success": max(row["success_rate"] for row in arms),
        "uniform_success": arms[-1]["success_rate"],
    }


def summarize():
    attribution = read("quality_balanced.json")
    anchor = read("anchor_cpu_libero_goal.json")
    attempt = read("mechanism_cpu_libero_goal_180s_attempt.json")
    result = read("mechanism_cpu_libero_goal.json")
    rows = [
        {
            "stage": "EXPLORATORY_HISTORY",
            "scene": run["scene"],
            "seed": run["seed"],
            "method": run["method"],
            "auc": run["auc"],
            "mean_success": run["final_success"],
            "reference_auc": run["bundle_auc"],
            "reference_mean_success": run["bundle_final_success"],
            "actual_ops_cost": run["cost"],
            "seconds": run["wall_seconds"],
            "status": "COMPLETED",
        }
        for run in attribution["runs"]
    ]
    for run in anchor["measurements"]:
        rows.append(
            {
                "stage": "LIBERO_CPU_ANCHOR",
                "scene": "libero_goal",
                "seed": run["seed"],
                "method": "uniform",
                "step": run["step"],
                "mean_success": run["mean_success"],
                "worst_task_success": run["worst_task_success"],
                "episodes": len(run["episodes"]),
                "seconds": run["train_seconds_cumulative"],
                "status": "COMPLETED",
            }
        )
    rows.append(
        {
            "stage": "LIBERO_CPU_MECHANISM",
            "scene": "libero_goal",
            "seed": attempt["seed"],
            "method": "seven_arm_180s_attempt",
            "step": anchor["selected_step"],
            "episodes": attempt["mechanism_resource_use"]["operations"][
                "probe_episodes_completed"
            ],
            "seconds": attempt["mechanism_resource_use"]["seconds"],
            "status": attempt["status"],
        }
    )
    mech = result["mechanism"] or {"arms": []}
    for i, arm in enumerate(mech["arms"]):
        rows.append(
            {
                "stage": "LIBERO_CPU_MECHANISM",
                "scene": "libero_goal",
                "seed": result["seed"],
                "method": "fixed_arm",
                "step": anchor["selected_step"] + C["K"],
                "arm": i + 1,
                "mix": "/".join(f"{w:.8f}" for w in arm["mixture"]),
                "mean_success": arm["success_rate"],
                "episodes": len(arm["episodes"]),
                "seconds": sum(r["seconds"] for r in arm["episodes"]),
                "status": "COMPLETED",
            }
        )
    header = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / "per_seed_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write(
        "paired_comparisons.json",
        {
            "historical_r3": {
                "stage": "EXPLORATORY",
                "seeds": list(range(95001, 95011)),
                "method": "quality_balanced",
                "reference": "bundle",
                "inference": attribution["comparisons"],
            },
            "robot_training_seed_inference": {
                "status": "INCONCLUSIVE",
                "independent_training_seeds": 1,
                "paired_tests_performed": 0,
            },
        },
    )
    if len(mech["arms"]) == 7:
        write("mechanism_summary.json", mechanism_summary(mech))
    files = {
        str(path.relative_to(ROOT)): sha256(path)
        for path in sorted(OUT.iterdir())
        if path.is_file() and path.name != "DELIVERY_MANIFEST.json"
    }
    manifest = read("manifest_cpu_libero_goal.json")
    write(
        "DELIVERY_MANIFEST.json",
        {
            "base_commit": C["base_commit"],
            "upstreams": UPSTREAMS,
            "source_sha256": source(),
            "result_sha256": files,
            "environment_data_checkpoints": "manifest_cpu_libero_goal.json",
            "anchor_split_sha256": manifest["split_sha256"],
        },
    )
