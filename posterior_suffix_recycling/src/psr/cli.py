import argparse
import json
import subprocess
import sys
import time
import fcntl
from pathlib import Path
import yaml
import torch
from psr.utils import ROOT, json_write, sha256
from psr.training.runner import METHODS, train


def configs(stage):
    base = yaml.safe_load((ROOT / "configs/common.yaml").read_text())
    runs = []
    for ti, task in enumerate(["can"] if stage == "pilot" else ["can", "square"]):
        for si, seed in enumerate([97] if stage == "pilot" else [0, 1, 2]):
            # Balanced cyclic shifts and reversal, determined before outcomes.
            shift = (ti * 3 + si) % 6
            order = METHODS[shift:] + METHODS[:shift]
            if (ti + si) % 2:
                order = list(reversed(order))
            for method in order:
                c = {
                    **base,
                    "stage": stage,
                    "task": task,
                    "seed": seed,
                    "method": method,
                    "adaptation_label": "adapted"
                    if method.endswith("_adapted")
                    else "strict_internal_estimator",
                    "primitive_steps": 131072 if stage == "pilot" else 1048576,
                    "run_id": f"{stage}_{task}_{method}_s{seed}",
                }
                c["M"] = 4 if method == "psr_m4" else 1
                if method == "reinflow_adapted":
                    c.update(actor_lr=0.000045, critic_lr=0.00065)
                runs.append(c)
    return runs


def execute_queue(stage, resume=False, record_blocked=False, hours=48):
    rows = configs(stage)
    json_write(ROOT / "configs" / f"{stage}_queue.json", rows)
    if stage == "main" and torch.cuda.is_available():
        frozen = ROOT / "configs/FROZEN.json"
        if not frozen.exists():
            raise RuntimeError(
                "Main protocol must be frozen after successful six-method pilot: psr freeze"
            )
        f = json.loads(frozen.read_text())
        if (
            f["common_config_sha256"] != sha256(ROOT / "configs/common.yaml")
            or f["main_queue_sha256"] != sha256(ROOT / "configs/main_queue.json")
            or f["protocol_sha256"] != sha256(ROOT / "docs/EXPERIMENT_PROTOCOL.md")
        ):
            raise RuntimeError("Frozen configuration mismatch")
    if not torch.cuda.is_available() and not record_blocked:
        raise RuntimeError(
            "BLOCKED_COMPUTE: no CUDA GPU; --record-blocked records accurate empty run manifests"
        )
    lock = ROOT / "cache/GPU_WORKER.lock"
    lock.parent.mkdir(exist_ok=True)
    with open(lock, "w") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = ROOT / "results/worker_budget.json"
        ledger = (
            json.loads(budget.read_text())
            if budget.exists()
            else {"elapsed_seconds": 0.0, "limit_seconds": 48 * 3600, "sessions": []}
        )
        start = time.perf_counter()
        remaining = min(
            hours * 3600, ledger["limit_seconds"] - ledger["elapsed_seconds"]
        )
        if remaining <= 0:
            raise RuntimeError("48h worker budget exhausted; no new jobs started")
        try:
            for c in rows:
                s = ROOT / "results/runs" / c["run_id"] / "status.json"
                previous = json.loads(s.read_text()) if s.exists() else {}
                if previous.get("status") == "COMPLETE":
                    continue
                elapsed = time.perf_counter() - start
                if elapsed >= remaining:
                    break
                should_resume = (
                    resume
                    and (ROOT / "checkpoints" / c["run_id"] / "latest.pt").exists()
                )
                status = train(
                    c, resume=should_resume, max_wall_seconds=remaining - elapsed
                )
                print(c["run_id"], status, flush=True)
                if status["status"] == "CHECKPOINTED":
                    break
        finally:
            elapsed = time.perf_counter() - start
            ledger["elapsed_seconds"] += elapsed if torch.cuda.is_available() else 0.0
            ledger["sessions"].append(
                {
                    "stage": stage,
                    "wall_seconds": elapsed,
                    "cuda_available": torch.cuda.is_available(),
                }
            )
            json_write(budget, ledger)


def freeze():
    for c in configs("pilot"):
        p = ROOT / "results/runs" / c["run_id"] / "status.json"
        if not p.exists() or json.loads(p.read_text()).get("status") != "COMPLETE":
            raise RuntimeError(
                "Cannot freeze main protocol before all six pilots complete and are reviewed"
            )
    # Review decision is recorded as a concrete development artifact, not inferred from test performance.
    decision = ROOT / "results/pilot_decision.json"
    if not decision.exists():
        raise RuntimeError(
            "Write pilot_decision.json with all trials, measured throughput, chosen configs and main-matrix duration estimate before freezing"
        )
    json_write(ROOT / "configs/main_queue.json", configs("main"))
    hashes = {
        "common_config_sha256": sha256(ROOT / "configs/common.yaml"),
        "main_queue_sha256": sha256(ROOT / "configs/main_queue.json"),
        "protocol_sha256": sha256(ROOT / "docs/EXPERIMENT_PROTOCOL.md"),
        "pilot_decision_sha256": sha256(decision),
    }
    json_write(ROOT / "configs/FROZEN.json", hashes)
    print(hashes)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in [
        "hardware",
        "fetch-upstreams",
        "fetch-data",
        "math",
        "parity",
        "smoke-env",
        "summarize",
        "freeze",
    ]:
        sub.add_parser(cmd)
    b = sub.add_parser("bc")
    b.add_argument("--task", choices=["can", "square"], required=True)
    b.add_argument("--family", choices=["flow", "diffusion"], required=True)
    b.add_argument("--steps", type=int, default=100000)
    b.add_argument("--device", default="cuda:0")
    b.add_argument("--resume", action="store_true")
    for cmd in ["pilot", "matrix"]:
        q = sub.add_parser(cmd)
        q.add_argument("--resume", action="store_true")
        q.add_argument("--record-blocked", action="store_true")
        q.add_argument("--hours", type=float, default=48)
    r = sub.add_parser("run")
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--resume", action="store_true")
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--max-wall-seconds", type=float)
    a = p.parse_args()
    scripts = {
        "hardware": "hardware.py",
        "fetch-upstreams": "fetch_upstreams.py",
        "fetch-data": "fetch_data.py",
        "math": "math_validation.py",
        "parity": "parity.py",
        "smoke-env": "smoke_env.py",
        "summarize": "summarize.py",
    }
    if a.cmd in scripts:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / scripts[a.cmd])],
            cwd=ROOT,
            check=True,
        )
    elif a.cmd == "bc":
        from psr.training.bc import train_bc

        lock = ROOT / "cache/GPU_WORKER.lock"
        lock.parent.mkdir(exist_ok=True)
        with open(lock, "w") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            budget = ROOT / "results/worker_budget.json"
            ledger = (
                json.loads(budget.read_text())
                if budget.exists()
                else {"elapsed_seconds": 0.0, "limit_seconds": 172800.0, "sessions": []}
            )
            remaining = ledger["limit_seconds"] - ledger["elapsed_seconds"]
            if remaining <= 0:
                raise RuntimeError("48h worker budget exhausted")
            start = time.perf_counter()
            try:
                train_bc(a.task, a.family, a.steps, a.device, a.resume, remaining)
            finally:
                if a.device.startswith("cuda") and torch.cuda.is_available():
                    secs = time.perf_counter() - start
                    ledger["elapsed_seconds"] += secs
                    ledger["sessions"].append(
                        {
                            "stage": "bc",
                            "task": a.task,
                            "family": a.family,
                            "wall_seconds": secs,
                        }
                    )
                    json_write(budget, ledger)
    elif a.cmd in ["pilot", "matrix"]:
        execute_queue(
            "pilot" if a.cmd == "pilot" else "main", a.resume, a.record_blocked, a.hours
        )
    elif a.cmd == "freeze":
        freeze()
    else:
        train(
            yaml.safe_load(a.config.read_text()), a.resume, a.device, a.max_wall_seconds
        )


if __name__ == "__main__":
    main()
