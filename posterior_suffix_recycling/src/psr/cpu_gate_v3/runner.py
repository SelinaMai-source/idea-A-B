"""Fingerprint, CPU measurement and complete-update restart for all stages."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
import importlib.metadata
import json
import math
import signal
from time import perf_counter

import numpy as np
import torch

from psr.cpu_gate.learn import atomic_save
from psr.cpu_gate_v2.runner import machine
from psr.utils import ROOT, json_write, model_hash, sha256
from .common import C, CKPT, CONFIG, OUT, digest


@dataclass(frozen=True)
class Run:
    stage: str
    task: str
    method: str
    seed: int
    eval_seed: int
    budget: int
    lr: float = 0.001
    radius: float = 0.01
    backend: str = "global_1"
    head_steps: int = 0
    seconds: float = 0.0
    schedule: str = "constant"

    @property
    def key(self):
        return f"{self.stage}-{self.task}-{self.method}-{self.seed}"


@lru_cache(maxsize=None)
def source(task):
    top = ROOT / "src/psr"
    files = [CONFIG, ROOT / "requirements.lock.txt", ROOT / "uv.lock"]
    files += [
        top / "cpu_gate_v3" / f"{x}.py" for x in ("runner", "common", "objectives")
    ]
    files += [
        top / "cpu_gate" / f"{m}.py" for m in ("learn", "tasks", "common", "posterior")
    ]
    files += [
        top / "samplers/strict.py",
        top / "models/flow.py",
        top / "utils.py",
        top / "envs/chunk.py",
    ]
    if task in ("LinearContext", "LinearSequence"):
        files.append(top / "cpu_gate_v3/p1.py")
    else:
        files.extend(
            [
                top / "cpu_gate_v3/neural.py",
                top / "cpu_gate_v3/baselines.py",
                top / "cpu_gate_v2/components.py",
                top / "cpu_gate_v2/runner.py",
                top / "evaluation/robot.py",
                ROOT / "third_party.lock.json",
                ROOT / "configs/cpu_gate_v3/upstreams.json",
                ROOT / "configs/cpu_gate_v1/protocol.json",
            ]
        )
        files.extend(sorted((top / "algorithms").glob("*.py")))
    return digest({str(p.relative_to(ROOT)): sha256(p) for p in files})


@lru_cache(maxsize=1)
def dependencies():
    return {
        n: importlib.metadata.version(n)
        for n in ("torch", "numpy", "scipy", "gymnasium", "gym", "mujoco")
    }


def fingerprint(config, problem, environment=None):
    return dict(
        run=asdict(config),
        source_sha256=source(config.task),
        config_sha256=sha256(CONFIG),
        data_and_evaluation=problem.provenance,
        actor_init_sha256=model_hash(problem.actor),
        critic_init_sha256=model_hash(problem.critic),
        machine=environment or machine(),
        dependencies=dependencies(),
    )


def validate_completed(row, fingerprint_value):
    if (
        row["fingerprint"] != fingerprint_value
        or digest(row["metadata"]) != fingerprint_value
    ):
        raise ValueError("completed run fingerprint mismatch")
    return row


def run(config, *, stop_updates=None, output=OUT, checkpoints=CKPT):
    started = perf_counter()
    if config.task.startswith("Linear"):
        from .p1 import Problem
    else:
        from .neural import Problem
    problem = Problem(config)
    metadata = fingerprint(config, problem)
    key = digest(metadata)
    identity = f"{config.key}-{key[:16]}"
    durable = output / "runs" / f"{identity}.json"
    checkpoint = checkpoints / "runs" / f"{identity}.pt"
    if durable.exists():
        existing = validate_completed(json.loads(durable.read_text()), key)
        if existing["status"] == "COMPLETE":
            return existing
    setup_seconds = perf_counter() - started
    warmup = 0.0
    costs = defaultdict(lambda: [0.0, 0])
    n = 0
    training = 0.0
    evaluation = 0.0
    earlier_wall = 0.0
    curve = []
    tail = []
    updates = 0
    state = None
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["fingerprint"] != key:
            raise ValueError("resume fingerprint mismatch")
        problem.load_state_dict(state["problem"])
        n, training, evaluation, setup_seconds, warmup, earlier_wall, updates = state[
            "progress"
        ]
        curve = state["curve"]
        costs.update(state["costs"])
        tail = state["updates"]
    elif config.seconds:
        # Warm irreversibly compiled kernels but restore every model, optimizer,
        # environment and RNG state to guarantee the common training start.
        import copy

        frozen = copy.deepcopy(problem.state_dict())
        mark = perf_counter()
        remaining = C["time_warmup_interactions"]
        while remaining:
            used, _ = problem.update(remaining)
            remaining -= used
        warmup = perf_counter() - mark
        problem.load_state_dict(frozen)

    def observe(final=False):
        nonlocal evaluation
        mark = perf_counter()
        result = problem.observe(final)
        evaluation += perf_counter() - mark
        curve.append({"interactions": n, "train_seconds": training, **result})

    if not curve:
        observe()

    def complete():
        return training >= config.seconds if config.seconds else n >= config.budget

    def checkpoint_now():
        atomic_save(
            dict(
                fingerprint=key,
                problem=problem.state_dict(),
                progress=(
                    n,
                    training,
                    evaluation,
                    setup_seconds,
                    warmup,
                    earlier_wall + perf_counter() - started,
                    updates,
                ),
                curve=curve,
                costs=dict(costs),
                updates=tail,
            ),
            checkpoint,
        )

    stopping = False

    def stop(sig, frame):
        nonlocal stopping
        stopping = True

    previous = [signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)]
    failure = None
    interval = max(1, config.budget // C["eval_points"])
    first = updates
    try:
        while not complete() and not stopping:
            if stop_updates is not None and updates - first >= stop_updates:
                break
            remaining = (
                C["rollout"] * 2
                if config.seconds
                else min(config.budget - n, interval - n % interval)
            )
            mark = perf_counter()
            used, stats = problem.update(remaining)
            training += perf_counter() - mark
            if used <= 0 or used > remaining:
                raise ValueError(
                    f"Invalid accounted interactions {used} of {remaining}"
                )
            n += used
            updates += 1
            for k, v in stats.items():
                if isinstance(v, (int, float)) and math.isfinite(v):
                    acc = costs[k]
                    acc[0] += v
                    acc[1] += 1
            if config.stage.startswith("p1") or config.method.startswith(
                ("joint_KL", "posterior_bound")
            ):
                tail.append({"interactions": n, **stats})
            if config.seconds:
                interval_seconds = config.seconds / C["eval_points"]
                crossed = training >= min(
                    config.seconds,
                    (1 + math.floor(curve[-1]["train_seconds"] / interval_seconds))
                    * interval_seconds,
                )
            else:
                crossed = n % interval == 0
            if crossed or complete():
                observe(final=complete())
                checkpoint_now()
    except (RuntimeError, ValueError, FloatingPointError) as error:
        failure = f"{type(error).__name__}: {error}"
    finally:
        for sig, handler in zip((signal.SIGINT, signal.SIGTERM), previous):
            signal.signal(sig, handler)
    status = "FAILED" if failure else "COMPLETE" if complete() else "INCOMPLETE"
    if status == "INCOMPLETE":
        checkpoint_now()
    if status == "COMPLETE":
        axis = "train_seconds" if config.seconds else "interactions"
        target = config.seconds or config.budget
        grid = np.asarray([p[axis] for p in curve])
        vals = np.asarray([p["return"] for p in curve])
        ix = grid < target
        auc = float(
            np.trapz(
                np.r_[vals[ix], np.interp(target, grid, vals)], np.r_[grid[ix], target]
            )
            / target
        )
    else:
        auc = None
    result = dict(
        id=identity,
        fingerprint=key,
        metadata=metadata,
        config=asdict(config),
        status=status,
        error=failure,
        interactions=n,
        curve=curve,
        auc=auc,
        initial_return=curve[0]["return"],
        final_return=curve[-1]["return"],
        final_success=curve[-1].get("success"),
        training_seconds=training,
        evaluation_seconds=evaluation,
        initialization_seconds=setup_seconds,
        warmup_seconds=warmup,
        end_to_end_seconds=earlier_wall + perf_counter() - started,
        time_overshoot=max(0.0, training - config.seconds) if config.seconds else None,
        updates=updates,
        diagnostics=dict(costs),
        update_diagnostics=tail,
    )
    temporary = durable.with_suffix(".tmp")
    json_write(temporary, result)
    temporary.replace(durable)
    return result
