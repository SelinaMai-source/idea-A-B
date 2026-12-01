"""Resumable paired CPU runs, with causal scoring at a real time budget."""

import copy
from collections import defaultdict
from dataclasses import asdict
import json
import math
import signal
from time import monotonic, perf_counter

import numpy as np
import torch

from psr.cpu_gate.learn import atomic_save
from psr.utils import model_hash

from .common import C, CKPT, OUT, atomic_json, digest, machine, source


def step_auc(curve, seconds):
    """Previous evaluation stays available until a later one is completed."""
    t = [x["training_seconds"] for x in curve]
    if not t or t[0] != 0 or t != sorted(t) or t[-1] > seconds:
        raise ValueError(
            "A causal AUC requires only checkpoints available by the cutoff"
        )
    y = np.asarray([x["return"] for x in curve])
    return float(np.dot(np.diff([*t, seconds]), y) / seconds)


def auc_interactions(curve, budget):
    return float(
        np.trapz([p["return"] for p in curve], [p["interactions"] for p in curve])
        / budget
    )


def run(spec, deadline, *, stop_after=None, output=OUT, checkpoints=CKPT):
    from .neural import Problem

    started = perf_counter()
    problem = Problem(spec)
    metadata = dict(
        config=asdict(spec),
        source_sha256=source(spec.task),
        machine=machine(),
        provenance=problem.provenance,
        actor_init=model_hash(problem.actor),
        critic_init=model_hash(problem.critic),
    )
    fp = digest(metadata)
    id_ = f"{spec.key}-{fp[:16]}"
    result_path = output / "runs" / f"{id_}.json"
    ckpt = checkpoints / "runs" / f"{id_}.pt"
    if result_path.exists():
        saved = json.loads(result_path.read_text())
        if digest(saved["metadata"]) != fp:
            raise ValueError(f"Stale result {id_}")
        if saved["status"] == "COMPLETE":
            return saved
    initialization = perf_counter() - started
    training = evaluation = warmup = earlier_wall = 0.0
    used = updates = 0
    curve = []
    records = []
    costs = defaultdict(lambda: [0.0, 0])
    segments = 1
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        if saved["fingerprint"] != fp:
            raise ValueError(f"Stale checkpoint {id_}")
        problem.load_state_dict(saved["problem"])
        (used, updates, training, evaluation, warmup, initialization, earlier_wall) = (
            saved["counters"]
        )
        curve, records = saved["curve"], saved["records"]
        costs.update(saved["costs"])
        segments = saved["segments"] + 1
    elif spec.seconds:
        initial = copy.deepcopy(problem.state_dict())
        left = C["warmup_interactions"]
        stamp = perf_counter()
        while left:
            amount, _ = problem.update(left)
            left -= amount
        problem.load_state_dict(initial)
        warmup = perf_counter() - stamp

    def evaluate(full=False):
        nonlocal evaluation
        stamp = perf_counter()
        result = problem.observe(final=full)
        evaluation += perf_counter() - stamp
        return result

    def observe():
        curve.append(dict(interactions=used, training_seconds=training, **evaluate()))

    def save():
        atomic_save(
            dict(
                fingerprint=fp,
                problem=problem.state_dict(),
                counters=(
                    used,
                    updates,
                    training,
                    evaluation,
                    warmup,
                    initialization,
                    earlier_wall + perf_counter() - started,
                ),
                costs=dict(costs),
                curve=curve,
                records=records,
                segments=segments,
            ),
            ckpt,
        )

    if not curve:
        observe()
    stopping = False

    def stop(sig, frame):
        nonlocal stopping
        stopping = True

    signals = (signal.SIGINT, signal.SIGTERM)
    previous = [signal.signal(s, stop) for s in signals]
    status, failure = "INCOMPLETE", None
    cutoff = None
    first_update = updates
    final = None
    try:
        while not stopping and monotonic() < deadline:
            if stop_after is not None and updates - first_update >= stop_after:
                break
            if (
                spec.seconds
                and training >= spec.seconds
                or not spec.seconds
                and used >= spec.budget
            ):
                status = "COMPLETE"
                break
            if spec.seconds:
                remaining = 256
            else:
                interval = spec.budget // C["interaction_eval_points"]
                remaining = min(spec.budget - used, interval - used % interval)
            stamp = perf_counter()
            if spec.seconds:
                # Retain the last completed actor for a non-preemptible update.
                # The shared snapshot rule is included in every method's clock.
                last_actor = {
                    k: v.clone() for k, v in problem.actor.state_dict().items()
                }
                problem.train_seconds = training
            amount, diagnostics = problem.update(remaining)
            duration = perf_counter() - stamp
            if not 0 < amount <= remaining:
                raise ValueError(
                    f"Incorrect interaction count {amount} for {remaining}"
                )
            if spec.seconds and training + duration > spec.seconds:
                problem.actor.load_state_dict(last_actor)
                cutoff = dict(
                    budget=spec.seconds,
                    last_available_seconds=training,
                    overshoot_seconds=training + duration - spec.seconds,
                    discarded_interactions=amount,
                    discarded_update_seconds=duration,
                    actual_including_crossing_update_seconds=training + duration,
                )
                status = "COMPLETE"
                break
            used += amount
            updates += 1
            training += duration
            diagnostics["whole_update_seconds"] = duration
            for k, v in diagnostics.items():
                if isinstance(v, (float, int)) and math.isfinite(v):
                    costs[k][0] += v
                    costs[k][1] += 1
            if spec.method.startswith(("joint_KL", "posterior_bound")):
                records.append(
                    dict(
                        interactions=used,
                        **{
                            k: v
                            for k, v in diagnostics.items()
                            if isinstance(v, (float, int)) and math.isfinite(v)
                        },
                    )
                )
            if spec.seconds:
                bin_seconds = spec.seconds / C["time_eval_points"]
                due = int(training / bin_seconds) > int(
                    curve[-1]["training_seconds"] / bin_seconds
                )
            else:
                due = used % interval == 0
            if due:
                observe()
                save()
        if not spec.seconds and used == spec.budget:
            status = "COMPLETE"
        if spec.seconds and training >= spec.seconds:
            status = "COMPLETE"
        if status == "COMPLETE":
            if curve[-1]["interactions"] != used:
                observe()
            final = evaluate(full=True)
            if spec.seconds:
                cutoff = cutoff or dict(
                    budget=spec.seconds,
                    last_available_seconds=training,
                    overshoot_seconds=0.0,
                    discarded_interactions=0,
                    discarded_update_seconds=0.0,
                    actual_including_crossing_update_seconds=training,
                )
                cutoff["actor_sha256"] = model_hash(problem.actor)
                atomic_save(
                    dict(
                        fingerprint=fp,
                        training_seconds=training,
                        interactions=used,
                        actor=problem.actor.state_dict(),
                        actor_sha256=cutoff["actor_sha256"],
                    ),
                    checkpoints / "strict_deadline" / f"{id_}.pt",
                )
        elif status == "INCOMPLETE":
            save()
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        status, failure = "FAILED", f"{type(exc).__name__}: {exc}"
    finally:
        for sig, handler in zip(signals, previous):
            signal.signal(sig, handler)
    score = None
    if status == "COMPLETE":
        score = (
            step_auc(curve, spec.seconds)
            if spec.seconds
            else auc_interactions(curve, spec.budget)
        )
    row = dict(
        id=id_,
        fingerprint=fp,
        metadata=metadata,
        config=asdict(spec),
        status=status,
        error=failure,
        curve=curve,
        auc=score,
        initial_return=curve[0]["return"],
        initial_success=curve[0].get("success"),
        final_return=final["return"] if final else None,
        final_success=final.get("success") if final else None,
        training_seconds=training,
        evaluation_seconds=evaluation,
        initialization_seconds=initialization,
        warmup_seconds=warmup,
        bc_seconds=problem.bc_seconds,
        bc_sha256=problem.provenance["BC_sha256"],
        end_to_end_seconds=earlier_wall + perf_counter() - started,
        updates=updates,
        interactions=used,
        cutoff=cutoff,
        segments=segments,
        diagnostics=dict(costs),
        update_diagnostics=records,
    )
    atomic_json(result_path, row)
    return row
