"""Paired cost-limited learners and isolated, causal time experiments."""

from collections import defaultdict
from dataclasses import asdict
import gzip
import hashlib
import json
import math
from time import monotonic, perf_counter
import traceback

import numpy as np

from .common import C, OUT, accepted_run_sources, digest, load, machine, source, write


def learner(spec, setup):
    if spec.route == "transport_ratio":
        from .transport_ratio import Learner

        return Learner(spec)
    if spec.route == "interruption_probe":
        from .interruption_probe import Learner

        return Learner(spec, setup["generation_cost"])
    from .bundle_replay import Learner

    return Learner(spec)


def auc(curve, seconds, budget):
    if seconds:
        t = [p["online_seconds"] for p in curve]
        assert t[0] == 0 and t[-1] <= seconds and t == sorted(t)
        return float(
            np.dot(np.diff([*t, seconds]), [p["return"] for p in curve]) / seconds
        )
    x = [p["cost"] for p in curve]
    y = [p["return"] for p in curve]
    assert x[0] == 0 and x[-1] <= budget
    if x[-1] < budget:
        x.append(budget)
        y.append(y[-1])
    return float(np.trapz(y, x) / budget)


def store_trace(spec, model, path):
    if spec.route == "interruption_probe":
        from .interruption_probe import COLS

        raw = {"columns": COLS, "rows": model.logs, "probe_selection": model.q_notes}
    elif spec.route == "bundle_replay":
        raw = {"bundle_allocation": model.logs, "counters": model.counts}
    else:
        return None
    packed = gzip.compress(
        json.dumps(raw, separators=(",", ":"), allow_nan=False).encode(), mtime=0
    )
    target = path.with_suffix(".json.gz")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp")
    temp.write_bytes(packed)
    temp.replace(target)
    return {"file": target.name, "sha256": hashlib.sha256(packed).hexdigest()}


def run(spec, setup, deadline):
    started = perf_counter()
    model = learner(spec, setup)
    metadata = dict(
        spec=asdict(spec),
        training_seed=spec.train_seed,
        evaluation_seed=spec.eval_seed,
        setup=digest(setup),
        initialization=model.initialization,
        machine=machine(),
        source=source(),
    )
    fingerprint = digest(metadata)
    id_ = f"{spec.key}-{fingerprint[:14]}"
    result = OUT / "runs" / f"{id_}.json"
    for existing_source in accepted_run_sources(spec):
        previous_fingerprint = digest(metadata | {"source": existing_source})
        previous = OUT / "runs" / f"{spec.key}-{previous_fingerprint[:14]}.json"
        if previous.exists():
            row = load(previous)
            if (
                row["fingerprint"] != previous_fingerprint
                or digest(row["metadata"]) != previous_fingerprint
            ):
                raise ValueError(f"stale run {previous.name}")
            if row["status"] == "COMPLETE":
                return row
    init = perf_counter() - started
    training = warmup = evaluation = 0.0
    spent = 0
    calls = 0
    curve = []
    costs = defaultdict(float)
    cutoff = None

    def observe():
        nonlocal evaluation
        stamp = perf_counter()
        p = model.observe()
        evaluation += perf_counter() - stamp
        curve.append({"cost": spent, "online_seconds": training, **p})

    if spec.seconds:
        state = model.snapshot()
        stamp = perf_counter()
        model.update(C["budget"][spec.route]["warm"])
        model.restore(state)
        warmup = perf_counter() - stamp
    observe()
    status, error = "INCOMPLETE", None
    try:
        while monotonic() < deadline:
            if (
                spec.seconds
                and training >= spec.seconds
                or not spec.seconds
                and spent >= spec.budget
            ):
                status = "COMPLETE"
                break
            remaining = spec.budget if spec.seconds else spec.budget - spent
            stamp = perf_counter()
            if spec.seconds:
                last = model.snapshot()
                if hasattr(model, "train_seconds"):
                    model.train_seconds = training
            amount, part = model.update(remaining)
            duration = perf_counter() - stamp
            if amount == 0 and spec.route == "bundle_replay" and not spec.seconds:
                status = "COMPLETE"
                break
            if not 0 < amount <= remaining:
                raise ValueError(f"Invalid cost {amount}/{remaining}")
            if spec.seconds and training + duration > spec.seconds:
                model.restore(last)
                cutoff = dict(
                    last_available=training,
                    discarded_cost=amount,
                    discarded_seconds=duration,
                    overshoot=training + duration - spec.seconds,
                )
                status = "COMPLETE"
                break
            training += duration
            spent += amount
            calls += 1
            for k, v in part.items():
                if isinstance(v, (int, float)) and math.isfinite(v):
                    costs[k] += v
            position = training if spec.seconds else spent
            previous = curve[-1]["online_seconds" if spec.seconds else "cost"]
            interval = (spec.seconds or spec.budget) / C["evaluation_bins"]
            if int(position / interval) > int(previous / interval):
                observe()
        if curve[-1]["cost"] != spent:
            observe()
    except (FloatingPointError, RuntimeError, ValueError) as exc:
        status, error = "FAILED", str(exc)
    if spec.seconds and status == "COMPLETE" and cutoff is None:
        cutoff = dict(
            last_available=training,
            discarded_cost=0,
            discarded_seconds=0.0,
            overshoot=0.0,
        )
    if status == "COMPLETE":
        trace = store_trace(spec, model, result)
    else:
        trace = None
    row = dict(
        id=id_,
        metadata=metadata,
        fingerprint=fingerprint,
        config=asdict(spec),
        status=status,
        error=error,
        auc=auc(curve, spec.seconds, spec.budget) if status == "COMPLETE" else None,
        final_return=curve[-1]["return"],
        final_success=curve[-1].get("success"),
        initial_return=curve[0]["return"],
        curve=curve,
        cost=spent,
        updates=calls,
        training_seconds=training,
        warmup_seconds=warmup,
        evaluation_seconds=evaluation,
        initialization_seconds=init,
        end_to_end_seconds=perf_counter() - started,
        unspent_cost=spec.budget - spent if not spec.seconds else None,
        cutoff=cutoff,
        cost_breakdown=dict(costs),
        trace=trace,
    )
    write(result, row)
    return row


def worker(bundle):
    spec, setup, deadline = bundle
    if monotonic() >= deadline:
        return dict(config=asdict(spec), status="NOT_RUN", error="CPU deadline")
    try:
        row = run(spec, setup, deadline)
    except Exception as exc:
        row = dict(
            config=asdict(spec),
            status="FAILED",
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        write(OUT / "errors" / f"{spec.key}.json", row)
    print(
        spec.key,
        row["status"],
        f"auc={row.get('auc')}",
        f"online={row.get('training_seconds',0):.3f}",
        row.get("error") or "",
        flush=True,
    )
    return row
