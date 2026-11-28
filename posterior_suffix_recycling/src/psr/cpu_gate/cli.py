"""Staged experiment scheduler for the fixed CPU-only research gate."""

import argparse
import datetime
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from psr.utils import ROOT, commit, sha256
from .common import (
    C,
    CONFIG,
    CKPT,
    OUT,
    BASE,
    FULL,
    TERMINAL,
    ORIGINAL,
    read,
    write,
    write_csv,
)
from .posterior import INITIAL, Kernel
from .learn import train_bc, run
from . import linear, nonlinear, regression


def specs():
    shortlist = read("component_selection.json")
    return {
        x.name: x
        for x in [
            *INITIAL,
            *(Kernel(**s) for s in shortlist["singletons"] + shortlist["combos"]),
        ]
    }


def manifest():
    files = [
        *Path(__file__).parent.glob("*.py"),
        *ROOT.glob("src/psr/algorithms/*.py"),
        ROOT / "src/psr/models/flow.py",
        ROOT / "src/psr/samplers/strict.py",
        ROOT / "src/psr/evaluation/robot.py",
        ROOT / "src/psr/envs/chunk.py",
        ROOT / "src/psr/utils.py",
        ROOT / "scripts/run_cpu_gate.sh",
    ]
    return {
        str(path.relative_to(ROOT)): sha256(path)
        for path in sorted(files)
        if path.exists()
    }


def budget_state():
    path = OUT / "budget.json"
    if path.exists():
        return read("budget.json")
    return dict(
        start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        target_seconds=C["cpu_target_seconds"],
        limit_seconds=C["cpu_limit_seconds"],
        charged_seconds=0.0,
        invocations=[],
    )


def correctness():
    for name, arg in [
        ("parity", ["--output", str(OUT / "parity.json")]),
        ("math_validation", ["--output-dir", str(OUT)]),
    ]:
        with (OUT / f"{name}.log").open("w") as log:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / f"{name}.py"), *arg],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    with (OUT / "pytest.log").open("w") as log:
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-c", "pyproject.toml"],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    lock = json.loads((ROOT / "third_party.lock.json").read_text())
    for name in ["dppo", "reinflow", "fpo"]:
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT / "cache" / name, text=True
        ).strip()
        assert lock[name]["commit"] == actual
    result = regression.execute()
    write(
        "correctness.json",
        dict(
            status="PASS",
            tests=(OUT / "pytest.log").read_text(),
            resume=result,
            parity={
                k: v for k, v in read("parity.json").items() if k != "source_sha256"
            },
            upstream_commits={
                name: lock[name]["commit"] for name in ["dppo", "reinflow", "fpo"]
            },
        ),
    )


def safe_run(task, method, lr, seed, stage, budget, deadline):
    try:
        r = run(
            task,
            method,
            specs().get(method),
            lr,
            seed,
            stage,
            budget,
            deadline=deadline,
        )
        if r["status"] != "COMPLETE":
            if time.time() >= deadline:
                raise TimeoutError(r["status"])
            raise InterruptedError(r["status"])
        print(
            r["run_id"],
            round(r["AUC"], 5),
            round(r["invocation_seconds"], 2),
            flush=True,
        )
        return r
    except Exception as error:
        status = (
            "TIMEOUT"
            if isinstance(error, TimeoutError)
            else "INTERRUPTED"
            if isinstance(error, InterruptedError)
            else "IMPLEMENTATION_FAILURE"
        )
        name = f"{stage}-{task}-{method}-{lr:g}-{seed}"
        write(
            f"failures/{name}.json",
            dict(
                stage=stage,
                task=task,
                method=method,
                seed=seed,
                lr=lr,
                status=status,
                reason=repr(error),
                traceback=traceback.format_exc(),
            ),
        )
        raise


def speed(deadline):
    shortlist = read("component_selection.json")
    methods = [
        *BASE,
        FULL,
        *[x["name"] for x in shortlist["singletons"] + shortlist["combos"]],
        "global_hard",
    ]
    rows = []
    for task, group in [
        ("T1", methods),
        (
            "T2",
            [
                TERMINAL,
                ORIGINAL,
                "fpo_adapted",
                *[x["name"] for x in shortlist["singletons"] + shortlist["combos"]],
            ],
        ),
    ]:
        for method in dict.fromkeys(group):
            row = safe_run(
                task, method, C["learning_rates"][0], 31001, "speed", 512, deadline
            )
            rows.append(
                {
                    key: row[key]
                    for key in [
                        "task",
                        "method",
                        "steps",
                        "train_seconds",
                        "eval_seconds",
                        "peak_rss_mb",
                    ]
                }
            )
    # Conservative worst candidate cost per task. Includes initial and 8 further evals.
    estimates = {}
    for budget in C["budget_options"]:
        estimates[str(budget)] = sum(
            n
            * max(
                r["train_seconds"] / 512 * budget + r["eval_seconds"] / 3 * 9
                for r in rows
                if r["task"] == task
            )
            for task, n in [("T1", 70), ("T2", 40)]
        )
    selected = C["preferred_budget"]
    if estimates[str(selected)] > C["cpu_target_seconds"] * 0.75:
        raise TimeoutError(
            "Even smallest registered confirmation budget exceeds the reserved target window"
        )
    write(
        "throughput.json",
        dict(
            probes=rows,
            confirmation_seconds_upper_estimate=estimates,
            selected_interaction_budget=selected,
            selection="Smallest pre-registered budget. Reserved remaining target time for development and report generation.",
        ),
    )


def development(deadline):
    selection = read("component_selection.json")
    singletons = [x["name"] for x in selection["singletons"]]
    combos = [x["name"] for x in selection["combos"]]
    allrows = []
    t1_methods = list(dict.fromkeys([*BASE, FULL, *singletons, "global_hard", *combos]))
    for seed in C["development_seeds"]:
        for method in np.roll(t1_methods, seed % len(t1_methods)):
            for lr in C["learning_rates"]:
                allrows.append(
                    safe_run(
                        "T1",
                        str(method),
                        lr,
                        seed,
                        "dev",
                        C["development_budget"],
                        deadline,
                    )
                )

    def best(method, rows, sign=1):
        groups = {
            lr: [x for x in rows if x["method"] == method and x["lr"] == lr]
            for lr in C["learning_rates"]
        }
        assert all(
            len(group) == len(C["development_seeds"]) for group in groups.values()
        )
        return min(
            groups.values(), key=lambda group: sign * np.mean([r["AUC"] for r in group])
        )

    best_rows = {m: best(m, allrows) for m in t1_methods}
    auc = lambda m: float(np.mean([r["AUC"] for r in best_rows[m]]))
    eligible = list(singletons)
    combinations = []
    for i, prefix in enumerate(["A_C", "B_C"]):
        m = prefix + "_soft"
        hard = prefix + "_hard"
        component = min([singletons[i], singletons[2]], key=auc)
        gain = (auc(component) - auc(m)) / auc(component)
        paired = [
            b["AUC"] - a["AUC"] for a, b in zip(best_rows[m], best_rows[component])
        ]
        passed = (
            gain >= C["combination_min_relative_gain"]
            and sum(x > 0 for x in paired) >= 2
        )
        if passed:
            eligible.append(m)
        combinations.append(
            dict(
                combination=m,
                hard_control=hard,
                hard_AUC=auc(hard),
                singleton=component,
                singleton_AUC=auc(component),
                combination_AUC=auc(m),
                terminal_AUC=auc(TERMINAL),
                relative_improvement=gain,
                paired_seed_improvements=json.dumps(paired),
                status="RETAIN" if passed else "ELIMINATED",
            )
        )
    write_csv(OUT / "combination_screen.csv", combinations)
    champions = sorted(eligible, key=lambda m: (auc(m), m in combos))[:2]
    t2_methods = [TERMINAL, ORIGINAL, champions[0], "fpo_adapted"]
    t2 = []
    for seed in C["development_seeds"]:
        for method in np.roll(t2_methods, seed % len(t2_methods)):
            for lr in C["learning_rates"]:
                t2.append(
                    safe_run(
                        "T2",
                        str(method),
                        lr,
                        seed,
                        "dev",
                        C["development_budget"],
                        deadline,
                    )
                )
    picks = dict(
        T1={m: best_rows[m][0]["lr"] for m in [*BASE, *champions]},
        T2={m: best(m, t2, -1)[0]["lr"] for m in t2_methods},
    )
    budget = read("throughput.json")["selected_interaction_budget"]
    write(
        "protocol_lock.json",
        dict(
            status="FROZEN",
            base_commit=commit(),
            frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            config_sha256=sha256(CONFIG),
            theory_sha256=sha256(ROOT / "docs/CPU_GATE_V1_THEORY.md"),
            protocol_sha256=sha256(ROOT / "docs/CPU_GATE_V1_PROTOCOL.md"),
            code_sha256=manifest(),
            settings=C,
            selected_budget=budget,
            frozen_methods=picks,
            champions=champions,
            samplers={k: v.__dict__ for k, v in specs().items()},
            development_selected_lr={m: x[0]["lr"] for m, x in best_rows.items()},
            development_AUC={m: auc(m) for m in t1_methods},
            independent_seeds=C["confirmation_seeds"],
            development_seeds=C["development_seeds"],
            bc_sha256={k: v["sha256"] for k, v in read("bc.json").items()},
        ),
    )
    print("Locked candidates", champions, flush=True)


def confirmation(deadline, task=None, method=None, seed=None):
    lock = read("protocol_lock.json")
    if (
        lock["status"] != "FROZEN"
        or lock["code_sha256"] != manifest()
        or lock["config_sha256"] != sha256(CONFIG)
        or lock["protocol_sha256"] != sha256(ROOT / "docs/CPU_GATE_V1_PROTOCOL.md")
        or lock["theory_sha256"] != sha256(ROOT / "docs/CPU_GATE_V1_THEORY.md")
    ):
        raise ValueError("Frozen confirmation source or config differs")
    if lock["samplers"] != {k: v.__dict__ for k, v in specs().items()}:
        raise ValueError("Frozen sampler settings differ")
    for family, expected in lock["bc_sha256"].items():
        if sha256(CKPT / f"bc_{family}.pt") != expected:
            raise ValueError(f"Frozen BC checkpoint differs: {family}")
    for s in [seed] if seed else lock["independent_seeds"]:
        if s not in lock["independent_seeds"]:
            raise ValueError("Use registered confirmation seeds")
        for t in [task] if task else ["T1", "T2"]:
            methods = lock["frozen_methods"][t]
            if method and method not in methods:
                raise ValueError("Method is not frozen for this task")
            for m in [method] if method else np.roll(list(methods), s % len(methods)):
                safe_run(
                    t,
                    str(m),
                    methods[m],
                    s,
                    "confirm",
                    lock["selected_budget"],
                    deadline,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "all",
            "correctness",
            "mechanism",
            "speed",
            "develop",
            "confirm",
            "report",
            "run",
        ],
    )
    parser.add_argument("--task", choices=["T1", "T2"])
    parser.add_argument("--method")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float, default=0.0001)
    args = parser.parse_args()
    torch.set_num_threads(C["threads"])
    OUT.mkdir(parents=True, exist_ok=True)
    # Prevent overlapping writers and concurrent use of the experiment budget.
    import fcntl

    with (ROOT / "cache/cpu_gate_v1.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(args)


def launch(args):
    ledger = budget_state()
    start = time.time()
    # Publish the open interval before any work. A normal exit closes it.
    previous = ledger.pop("active_invocation_start_unix", None)
    if previous is not None:
        ledger["charged_seconds"] += max(0.0, start - previous)
    ledger["active_invocation_start_unix"] = start
    write("budget.json", ledger)
    deadline = start + max(0, ledger["limit_seconds"] - ledger["charged_seconds"])
    status = "COMPLETE"
    try:
        if (
            args.stage in ["all", "correctness"]
            and not (OUT / "correctness.json").exists()
        ):
            correctness()
        if args.stage in ["all", "mechanism"]:
            if not (OUT / "linear_correctness.json").exists():
                linear.execute()
            if not (OUT / "bc.json").exists():
                train_bc()
            if not (OUT / "component_selection.json").exists():
                nonlinear.execute()
        if args.stage in ["all", "speed"] and not (OUT / "throughput.json").exists():
            speed(deadline)
        if (
            args.stage in ["all", "develop"]
            and not (OUT / "protocol_lock.json").exists()
        ):
            development(deadline)
        if args.stage in ["all", "confirm"]:
            confirmation(deadline, args.task, args.method, args.seed)
        if args.stage == "run":
            if not all([args.task, args.method, args.seed]):
                raise ValueError("run needs task, method and seed")
            if args.seed not in C["development_seeds"]:
                raise ValueError("Use a development seed for a standalone run")
            safe_run(
                args.task,
                args.method,
                args.lr,
                args.seed,
                "dev",
                C["development_budget"],
                deadline,
            )
        if args.stage in ["all", "report"]:
            from .report import execute as report

            report()
    except BaseException:
        status = "INTERRUPTED_OR_FAILED"
        raise
    finally:
        elapsed = time.time() - start
        ledger.pop("active_invocation_start_unix", None)
        ledger["charged_seconds"] += elapsed
        ledger["invocations"].append(
            dict(stage=args.stage, seconds=elapsed, status=status, argv=sys.argv)
        )
        write("budget.json", ledger)
        write(
            "manifest.json",
            dict(
                base_commit=commit(),
                reference_commit="bfec807897605c975327b846332dad1968024edc",
                code_sha256=manifest(),
                provenance="Frozen source file hashes record pending modifications before final Git commit.",
                python=sys.version,
                pytorch=torch.__version__,
                numpy=np.__version__,
                platform=platform.platform(),
                cpu=subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
                ).strip()
                if sys.platform == "darwin"
                else platform.processor(),
                device="cpu",
                threads=C["threads"],
                commands=ledger["invocations"],
                end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                protocol_sha256=sha256(CONFIG),
                third_party_lock_sha256=sha256(ROOT / "third_party.lock.json"),
                eval_seeds={
                    "development": 61001,
                    "confirmation": 97001,
                    "rollout_seed_offsets": [1, 2, 3, 4],
                },
                requirements_sha256=sha256(
                    ROOT / "configs/cpu_gate_v1/requirements.txt"
                ),
            ),
        )


if __name__ == "__main__":
    main()
