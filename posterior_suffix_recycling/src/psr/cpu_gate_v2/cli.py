"""Command line for v2 CPU correctness, staged sweeps and replay."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import subprocess
import sys
import time

from psr.cpu_gate import linear
from psr.cpu_gate.common import TERMINAL, write_csv
from psr.cpu_gate.learn import build, train_bc
from psr.utils import ROOT, json_write, sha256

from . import analytic, figures, mechanism, nuisance_probe, regression
from .experiment import (
    best_settings,
    combinations,
    confirmations,
    develop,
    freeze,
    fixed_workers,
    load,
    mechanism_selection,
    sensitivity,
)
from .runner import (
    BENCHMARK,
    C,
    CHECKPOINTS,
    METHODS,
    OUT,
    PROTOCOL,
    Run,
    configure_cpu,
    demonstration_hash,
    machine,
    source_hash,
)
from .summary import summarize


@contextmanager
def worker():
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    with (CHECKPOINTS / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(
                "A CPU v2 training or validation process is already active"
            ) from error
        yield


def capacity():
    rows = []
    for task, methods in [
        ("T1", [TERMINAL, "fpo_adapted", "dppo_adapted", "reinflow_adapted"]),
        ("T2", [TERMINAL, "fpo_adapted"]),
    ]:
        for method in methods:
            actor, critic, bc = build(task, method, C["development_seeds"][0])
            rows.append(
                dict(
                    task=task,
                    method=method,
                    actor_architecture="2×64 + time embedding",
                    critic_architecture="2×64",
                    actor_total=sum(p.numel() for p in actor.parameters()),
                    actor_trainable=sum(
                        p.numel() for p in actor.parameters() if p.requires_grad
                    ),
                    critic_trainable=sum(
                        p.numel() for p in critic.parameters() if p.requires_grad
                    ),
                    checkpoint=bc.name if bc else None,
                    source_sha256=source_hash(),
                )
            )
    write_csv(OUT / "model_capacity.csv", rows)


def manifest():
    bc = load("bc.json")
    capacity()
    json_write(
        OUT / "manifest.json",
        dict(
            benchmark=BENCHMARK,
            machine=machine(),
            source_sha256=source_hash(),
            protocol_sha256=sha256(PROTOCOL),
            selection_code_sha256=sha256(ROOT / "src/psr/cpu_gate_v2/experiment.py"),
            git_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            dependencies_sha256=sha256(ROOT / "requirements.lock.txt"),
            upstream=json.loads((ROOT / "third_party.lock.json").read_text()),
            data_sha256=demonstration_hash(),
            bc=bc,
            prepared_unix=time.time(),
            execution_device="cpu",
            prior_iteration="a195714bd7e038a81cad394eaeddd1dd484cddef",
        ),
    )


def correctness():
    logs = CHECKPOINTS / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for script, arguments in (
        ("parity", ["--output", str(OUT / "parity.json")]),
        ("math_validation", ["--output-dir", str(OUT)]),
        ("cpu_gate_v2_parity", []),
    ):
        with (logs / f"{script}.log").open("w") as log:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / f"{script}.py"), *arguments],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    linear.execute(OUT)
    analytic.execute()
    nuisance_probe.execute()
    regression.execute()
    test = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-c", str(ROOT / "pyproject.toml")],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    (OUT / "pytest.log").write_text(test.stdout + test.stderr)
    json_write(
        OUT / "test_summary.json",
        dict(
            status="PASS" if test.returncode == 0 else "FAILED",
            output=test.stdout.strip().splitlines()[-1],
            returncode=test.returncode,
            correctness_wall_seconds=time.perf_counter() - start,
            source_sha256=source_hash(),
        ),
    )
    test.check_returncode()
    print(test.stdout, end="", flush=True)


def report(make_figures=True):
    rows, curves, pairs, decision, lock, timing = summarize()
    if make_figures:
        figures.execute(rows, curves, pairs, lock)
    from .write_reports import execute

    execute(rows, pairs, decision, lock, timing)


def staged(command):
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    execution_path = OUT / "learning_execution.json"
    previous = load(execution_path.name) if execution_path.exists() else {}
    elapsed = previous.get("wall_seconds", 0)
    deadline = started + max(0, C["cpu_limit_seconds"] - elapsed)
    status, checkpoint_stage, failure = "INCOMPLETE", command, None
    train_bc(OUT)
    manifest()
    if command == "correctness":
        correctness()
        return
    if command == "all":
        if (
            not (OUT / "test_summary.json").exists()
            or load("test_summary.json")["source_sha256"] != source_hash()
        ):
            correctness()
        if not (OUT / "mechanism_complete.json").exists():
            mechanism.execute()
    try:
        checkpoint_stage = "develop"
        selection = mechanism_selection()
        development = develop(selection, deadline)
        settings = best_settings(development)
        json_write(OUT / "development_settings.json", settings)
        checkpoint_stage = "combinations"
        combos, params = combinations(selection, settings, development, deadline)
        checkpoint_stage = "protocol_lock"
        lock = freeze(selection, settings, combos, params, deadline)
        if command != "develop":
            checkpoint_stage = "confirm"
            confirmations(lock, deadline, "confirm")
            checkpoint_stage = "time"
            confirmations(lock, deadline, "time")
            checkpoint_stage = "hk"
            sensitivity(lock, deadline)
        status = "COMPLETE" if command != "develop" else "DEVELOPMENT_COMPLETE"
    except (InterruptedError, TimeoutError, KeyboardInterrupt) as error:
        failure = str(error) or type(error).__name__
        print(failure, file=sys.stderr)
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        json_write(
            execution_path,
            dict(
                status=status,
                stage=checkpoint_stage,
                wall_seconds=elapsed + time.time() - started,
                failure=failure,
                fixed_interaction_workers=fixed_workers(),
                timing_workers=1,
            ),
        )
    report()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("all", "resume", "correctness", "develop", "report", "figures"):
        sub.add_parser(command)
    component = sub.add_parser("component")
    component.add_argument("name", nargs="?")
    one = sub.add_parser("run")
    one.add_argument("--task", choices=["T1", "T2"], required=True)
    one.add_argument(
        "--method",
        choices=[
            TERMINAL,
            "full_joint_exact",
            "dppo_adapted",
            "reinflow_adapted",
            "fpo_adapted",
            *METHODS,
        ],
        required=True,
    )
    one.add_argument("--seed", type=int, required=True)
    one.add_argument("--lr", type=float, default=0.0003)
    one.add_argument("--schedule", choices=["constant", "linear"], default="linear")
    one.add_argument("--protocol", choices=["A", "B"], default="B")
    one.add_argument("--budget", type=int, default=C["development_budget"])
    one.add_argument("--K", type=int, choices=[1, 2, 4], default=C["K"])
    one.add_argument("--updates", type=int)
    return p


def main():
    args = parser().parse_args()
    configure_cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command in ("report", "figures"):
        if args.command == "report":
            report()
        else:
            rows, curves, pairs, _, lock, _ = summarize()
            figures.execute(rows, curves, pairs, lock)
        return
    with worker():
        if args.command == "component":
            train_bc(OUT)
            mechanism.execute(args.name)
        elif args.command == "run":
            train_bc(OUT)
            spec = Run(
                args.task,
                args.method,
                args.seed,
                args.lr,
                args.schedule,
                "single",
                args.protocol,
                args.budget,
                K=args.K,
            )
            from .runner import run

            result = run(spec, stop_updates=args.updates)
            print(
                json.dumps(
                    {
                        k: result[k]
                        for k in [
                            "id",
                            "status",
                            "interactions",
                            "optimizer_steps",
                            "training_seconds",
                        ]
                    },
                    indent=2,
                )
            )
        else:
            staged("all" if args.command == "resume" else args.command)


if __name__ == "__main__":
    main()
