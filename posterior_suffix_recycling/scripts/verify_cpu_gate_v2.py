"""Audit the registered experiment matrix and artifact provenance."""

from collections import Counter
import json

from psr.cpu_gate.common import digest
from psr.cpu_gate_v2.experiment import load
from psr.cpu_gate_v2.runner import C, OUT, all_results, source_hash
from psr.utils import ROOT, json_write


def main():
    lock = load("protocol_lock.json")
    assert lock["lock_sha256"] == digest(
        {k: v for k, v in lock.items() if k != "lock_sha256"}
    )
    assert lock["source_sha256"] == source_hash()
    records = all_results()
    by_spec = {}
    for record in records:
        data, meta = record["run"], record["metadata"]
        assert record["fingerprint"] == digest(meta)
        assert record["id"].endswith(record["fingerprint"][:20])
        assert meta["machine"]["threads"] == 1
        assert meta["source_sha256"] == source_hash()
        assert record["optimizer_steps"] > 0
        if data["stage"] not in ("confirm", "time"):
            continue
        assert record["status"] == "COMPLETE"
        assert data["seed"] in lock["held_out_seeds"]
        assert data["eval_seed"] == lock["eval_seed"]
        assert data["budget"] == C["confirmation_budget"]
        task, method, protocol = data["task"], data["method"], data["protocol"]
        selected = lock["methods"][task][protocol][method]
        assert (data["lr"], data["schedule"], data["component"]) == (
            selected["lr"],
            selected["schedule"],
            selected["component"],
        )
        assert data["K"] == C["K"]
        for point in record["curve"]:
            n = point["step"]
            expected = (
                C["T1_eval_contexts"]
                if task == "T1"
                else (
                    C["T2_final_episodes"]
                    if point == record["curve"][-1]
                    else C["T2_eval_episodes"]
                )
            )
            assert point["eval_count"] == expected
            if task == "T1":
                assert (
                    point["primitive_steps"] == data["K"] * n
                    and point["context_queries"] == n
                )
            else:
                assert point["primitive_steps"] == n and 0 <= point["success"] <= 1
        if data["stage"] == "confirm":
            assert record["interactions"] == C["confirmation_budget"]
            assert data["time_budget"] == 0
        else:
            assert data["time_budget"] == lock["time_budget_seconds"][task]
            assert record["training_seconds"] >= data["time_budget"]
        key = (data["stage"], task, protocol, method, data["seed"])
        assert key not in by_spec
        by_spec[key] = record
    required = {
        (stage, task, protocol, method, seed)
        for task, protocols in lock["methods"].items()
        for stage in ("confirm", "time")
        for protocol, methods in protocols.items()
        if stage == "confirm" or protocol == "A"
        for method in (methods if stage == "confirm" else lock["time_methods"][task])
        for seed in lock["held_out_seeds"]
    }
    assert required == by_spec.keys()
    hk_rows = [r for r in records if r["run"]["stage"] == "hk"]
    assert len(hk_rows) == 150 and all(r["status"] == "COMPLETE" for r in hk_rows)
    equal_curves = 0
    for task in ("T1", "T2"):
        for seed in C["development_seeds"]:
            group = {
                r["run"]["method"]: r["curve"]
                for r in hk_rows
                if r["run"]["task"] == task
                and r["run"]["seed"] == seed
                and r["run"]["K"] == C["H"]
            }
            metric = "reward" if task == "T1" else "discounted_return"
            values = [
                tuple(point[metric] for point in group[m])
                for m in [
                    "terminal_only_exact",
                    "global_1",
                    "guide_full",
                    "shared_rank8",
                ]
            ]
            assert all(v == values[0] for v in values)
            equal_curves += 1
    assert load("learning_execution.json")["status"] == "COMPLETE"
    assert load("decision.json")["robot_baseline_superiority"] == "NOT_TESTED"
    figures = list((ROOT / "reports/cpu_gate_v2/figures").glob("*.png"))
    assert len(figures) == 11 and all(p.stat().st_size > 5000 for p in figures)
    checks = dict(
        status="PASS",
        source_sha256=source_hash(),
        durable_runs=len(records),
        protocol_blocks=len(required),
        figures=len(figures),
        experiment_counts=dict(Counter(r["run"]["stage"] for r in records)),
        verified_source_and_run_fingerprints=True,
        verified_evaluation_pools=True,
        verified_frozen_methods=True,
        H_equals_K_seed_blocks_identical_raw_learning_curves=equal_curves,
        verified_actual_training_budgets=True,
    )
    json_write(OUT / "delivery_verification.json", checks)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
