"""Bounded development-only comparisons with separately timed public evaluation."""

from contextlib import nullcontext
from time import monotonic

import numpy as np
import torch

from psr.utils import sha256

from .bc import clone_trainer, install_seed
from .common import C, read, source, write
from .experiment import anchor_file, metrics, pool, runtime, tag
from .robot import Demonstrations, Environments
from .selection import (
    Ledger,
    Trials,
    aioli_success,
    datamil_group_meta,
    finite_selector,
    mechanism,
)

METHODS = (
    "uniform",
    "quality_uniform",
    "local_progress",
    "aioli_success_adapted",
    "datamil_group_meta_adapted",
    "paired_finite_update",
)


def main_trace(
    method, data, anchor, device, probe, wall_seconds, ids, reserve_main_seconds=0.0
):
    ledger = Ledger(wall_seconds)
    state = anchor
    prior = np.full(len(data.tasks), 1 / len(data.tasks))
    previous = None
    local_choice = prior
    decisions = []
    trace = [(0.0, anchor)]
    fraction = [0.25, 0.50, 0.75]
    next_mark = 0
    timeout = None
    simple = method in ("uniform", "quality_uniform", "local_progress")
    continuous = None
    if simple:
        with ledger.time("main_initial_restore"):
            continuous = clone_trainer(data, anchor, device)
            continuous.synchronize()
    while monotonic() < ledger.deadline:
        trials = Trials(data, state, device, probe, ledger)
        before = ledger.elapsed()
        mixture = trials.uniform
        details = {}
        main_deadline = ledger.deadline
        try:
            if not simple:
                ledger.deadline -= reserve_main_seconds
                ledger.guard()
            if method == "local_progress":
                mixture = local_choice
            elif method == "aioli_success_adapted":
                mixture, details = aioli_success(
                    trials, prior, ids[: C["calibration_per_task"]]
                )
                prior = mixture
            elif method == "datamil_group_meta_adapted":
                mixture, details = datamil_group_meta(trials)
            elif method == "paired_finite_update":
                mixture, details, prior = finite_selector(trials, prior, ids)
        except TimeoutError as exc:
            mixture = trials.uniform
            details = {"chosen": "uniform", "reason": f"selection time limit: {exc}"}
        finally:
            ledger.deadline = main_deadline
        pre_main = ledger.elapsed()
        last_state = state
        last_available = (
            trace[-1][0] if not decisions else decisions[-1]["available_seconds"]
        )
        try:
            restore = nullcontext([continuous]) if simple else trials.model()
            with restore as model:
                current = model[0]
                try:
                    if method == "local_progress" and previous is None:
                        with ledger.time("validation_scoring"):
                            previous = current.validation()
                    trials.train(
                        current,
                        mixture,
                        main=True,
                        split="quality" if method == "quality_uniform" else "train",
                    )
                    with ledger.time("main_checkpoint_and_switch"):
                        next_state = current.snapshot()
                    state = next_state
                    available = ledger.elapsed()
                    if available > wall_seconds:
                        state = last_state
                        raise TimeoutError(
                            "Completed snapshot after algorithm deadline"
                        )
                    decisions.append(
                        {
                            "start_seconds": before,
                            "pre_main_seconds": pre_main,
                            "available_seconds": available,
                            "steps": state["steps"],
                            "mixture": mixture.tolist(),
                            "selection": details,
                        }
                    )
                    while (
                        next_mark < len(fraction)
                        and available > wall_seconds * fraction[next_mark]
                    ):
                        if last_available > trace[-1][0]:
                            trace.append((last_available, last_state))
                        next_mark += 1
                    if method == "local_progress":
                        with ledger.time("validation_scoring"):
                            now = current.validation()
                            gain = (previous - now) / np.maximum(previous, 1e-8)
                            local_choice = (
                                0.5 * trials.uniform
                                + 0.5 * np.eye(len(now))[int(np.argmax(gain))]
                            )
                            previous = now
                finally:
                    del current
        except TimeoutError as exc:
            timeout = f"main: {exc}"
            break
    if decisions and decisions[-1]["available_seconds"] > trace[-1][0]:
        trace.append((decisions[-1]["available_seconds"], state))
    completed = state["steps"] - anchor["steps"]
    return trace, {
        "method": method,
        "budget_seconds": wall_seconds,
        "main_time_reserved_before_probes_seconds": reserve_main_seconds,
        "algorithm_wall_seconds": ledger.elapsed(),
        "charged_seconds": dict(ledger.cost),
        "operations": dict(ledger.count),
        "completed_main_steps": completed,
        "uncommitted_main_updates": ledger.count["main_updates"] - completed,
        "decisions": decisions,
        "time_limit_stop": timeout,
        "partial_probe_at_timeout": ledger.partial_probe,
    }


def public_eval(trace, data, public, budget, deadline=None):
    started = monotonic()
    checkpoints = []
    ids = public.indices[: C["public_final_episodes"]]
    for t, state in trace:
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError("Public evaluation deadline reached")
        # Public eval is out of the method budget and always CPU. All methods
        # receive the same observation preprocessing and evaluation execution.
        model = clone_trainer(data, state, "cpu")
        rows = public.rollout(model, ids, deadline)
        del model
        checkpoints.append(
            {
                "available_seconds": t,
                "step": state["steps"],
                "episodes": rows,
                **metrics(rows),
            }
        )
    times = [r["available_seconds"] for r in checkpoints] + [budget]
    auc = (
        sum(
            (hi - lo) * r["mean_success"]
            for lo, hi, r in zip(times, times[1:], checkpoints)
        )
        / budget
    )
    final = checkpoints[-1]
    initial = checkpoints[0]
    return {
        "public_eval_seconds": monotonic() - started,
        "public_reset_ids": ids,
        "sampled_availability_time_auc": auc,
        "fixed_budget_success": final["mean_success"],
        "worst_task_success": final["worst_task_success"],
        "task_success": final["task_success"],
        "forgetting_vs_anchor": {
            task: max(0.0, initial["task_success"][task] - value)
            for task, value in final["task_success"].items()
        },
        "eval_trace": checkpoints,
    }


def run_pilot(backend, device, *, deadline=None, mechanism_only=False):
    started = monotonic()
    ident = tag(device, backend)
    path = f"{'mechanism' if mechanism_only else 'pilot'}_{ident}.json"
    anchor_run = read(f"anchor_{ident}.json")
    anchor_step = anchor_run["selected_step"]
    if anchor_step is None:
        write(
            path,
            {
                "status": "BUDGET_UNDERPOWERED",
                "reason": "no qualifying development anchor",
            },
        )
        return
    seed = C["development_seed"]
    install_seed(seed)
    data = Demonstrations(backend)
    bank = Environments(backend)
    result = {
        "status": "INCONCLUSIVE",
        "scope": "one development seed",
        "seed": seed,
        "device": device,
        "backend": backend,
        "runtime": runtime(),
        "source_sha256": source(),
        "mechanism": None,
        "methods": [],
    }
    try:
        file = anchor_file(device, backend, anchor_step)
        manifest = read(f"manifest_{ident}.json")
        result["anchor_sha256"] = sha256(file)
        anchor_meta = next(
            r for r in manifest["checkpoints"] if r["steps"] == anchor_step
        )
        if (
            anchor_meta["sha256"] != result["anchor_sha256"]
            or data.fingerprint != manifest["split_sha256"]
        ):
            raise ValueError("Development anchor hash or split fingerprint changed")
        anchor = torch.load(file, map_location="cpu", weights_only=False)
        probe = pool(bank, "probe")
        ids = probe.indices
        cap = C["costed_pilot_seconds_per_method"]
        mechanism_cap = C["mechanism_budget_seconds"]
        if deadline is not None and deadline - monotonic() < mechanism_cap:
            raise TimeoutError("Remaining cap below mechanism allocation")
        ledger = Ledger(mechanism_cap)
        trials = Trials(data, anchor, device, probe, ledger)

        def persist(partial):
            result["mechanism"] = partial
            write(path, result)

        result["mechanism"] = mechanism(trials, ids, persist)
        mech = result["mechanism"]
        mech.update(
            seconds=ledger.elapsed(),
            charged_seconds=dict(ledger.cost),
            operations=dict(ledger.count),
        )
        result["end_to_end_seconds"] = monotonic() - started
        write(path, result)
        if mechanism_only:
            return
        # Selection never receives the terminal evaluation pool. Finish all
        # timed training first, then evaluate stored snapshots on CPU.
        traces = []
        resource_file = (
            "RESOURCE_PROFILE_cuda.json"
            if device == "cuda"
            else "RESOURCE_PROFILE.json"
        )
        measured = read(resource_file)["profile"]
        reserve = min(cap / 2, 2 * measured["estimated_k_updates_and_clone_seconds"])
        for method in METHODS:
            if deadline is not None and deadline - monotonic() < cap:
                raise TimeoutError("Remaining cap below a full method allocation")
            trace, record = main_trace(
                method,
                data,
                anchor,
                device,
                probe,
                cap,
                ids,
                reserve_main_seconds=0.0 if method in METHODS[:3] else reserve,
            )
            traces.append(trace)
            result["methods"].append(record)
            result["end_to_end_seconds"] = monotonic() - started
            write(path, result)
        public = pool(bank, "eval")
        for trace, record in zip(traces, result["methods"]):
            record.update(public_eval(trace, data, public, cap, deadline))
            record["method_end_to_end_seconds"] = (
                record["algorithm_wall_seconds"] + record["public_eval_seconds"]
            )
            result["end_to_end_seconds"] = monotonic() - started
            write(path, result)
    except TimeoutError as exc:
        result.update(
            status="BUDGET_UNDERPOWERED",
            reason=str(exc),
            end_to_end_seconds=monotonic() - started,
        )
        if "ledger" in locals():
            result["mechanism_resource_use"] = {
                "seconds": ledger.elapsed()
                if result["mechanism"] is None
                else result["mechanism"].get("seconds", ledger.elapsed()),
                "charged_seconds": dict(ledger.cost),
                "operations": dict(ledger.count),
                "partial_probe_at_timeout": ledger.partial_probe,
            }
        write(path, result)
    finally:
        bank.close()
