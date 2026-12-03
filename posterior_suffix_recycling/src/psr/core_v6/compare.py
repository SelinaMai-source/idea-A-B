"""R0 development-only paired rollout comparisons and per-method ledgers."""

from contextlib import contextmanager, nullcontext
from time import monotonic

import numpy as np
import torch

from psr.core_v5.bc import install_seed
from psr.core_v5.experiment import metrics
from psr.core_v5.selection import Ledger, Trials, aioli_success, datamil_group_meta
from psr.core_v5.common import C as V5
from psr.utils import sha256

from .calibration import path_for, save_checkpoint
from .common import C, check_time, read, write
from .decision import finite_update
from .libero import DemoData, Learner, Pool, checked_banks, clone, extract_demos

K = V5["K"]
SIMPLE = {"uniform", "uniform_ema"}


class RobotTrials(Trials):
    @contextmanager
    def model(self, state=None):
        with self.ledger.time("clone_restore"):
            model = clone(
                self.data, self.state if state is None else state, self.device
            )
            model.synchronize()
            self.ledger.count["restores"] += 1
        handle = [model]
        del model
        try:
            yield handle
        finally:
            handle.clear()


def one_method(name, data, anchor, device, probe, budget, reserve):
    ledger = Ledger(budget)
    method_deadline = ledger.deadline
    mixture = prior = np.full(len(data.tasks), 1 / len(data.tasks))
    decisions = []
    initial = last = anchor
    snapshots = [(0.0, anchor)]
    midtimes = [f * budget for f in C["r0_grid_fractions"][1:-1]]
    first_k = None
    last_time = 0.0
    terminal = None
    continuous = None
    if name in SIMPLE:
        with ledger.time("main_initial_restore"):
            continuous = clone(data, initial, device)
            if name == "uniform_ema":
                continuous.enable_ema()
            continuous.synchronize()
    while monotonic() < method_deadline:
        before = ledger.elapsed()
        trials = RobotTrials(data, last, device, probe, ledger)
        info = {"method": name}
        mixture = trials.uniform
        try:
            if name not in SIMPLE:
                ledger.deadline = method_deadline - reserve
                ledger.guard()
                if name == "aioli_success_adapted":
                    mixture, info = aioli_success(
                        trials, prior, probe.indices[: C["r0_response_resets_per_task"]]
                    )
                    prior = mixture
                elif name == "datamil_group_meta_adapted":
                    mixture, info = datamil_group_meta(trials)
                elif name == "finite_update":
                    mixture, info, prior = finite_update(trials, prior, probe.indices)
        except TimeoutError as exc:
            info = {"chosen": "uniform", "timeout": str(exc)}
        finally:
            ledger.deadline = method_deadline
        selection_end = ledger.elapsed()
        record = {
            "start_s": before,
            "selection_end_s": selection_end,
            "proposed_and_executed_mixture": mixture.tolist(),
            "selection": info,
            "accepted_main_block": False,
        }
        try:
            if continuous is not None:
                context = nullcontext([continuous])
            else:
                context = trials.model(last)
            with context as handle:
                trials.train(handle[0], mixture, main=True)
                with ledger.time("main_snapshot_and_switch"):
                    state = handle[0].snapshot()
            now = ledger.elapsed()
            if now > budget:
                raise TimeoutError("model became available after budget")
        except TimeoutError as exc:
            terminal = str(exc)
            if name not in SIMPLE:
                decisions.append(record)
            break
        while midtimes and now > midtimes[0]:
            if last_time > snapshots[-1][0]:
                snapshots.append((last_time, last))
            midtimes.pop(0)
        last, last_time = state, now
        if first_k is None:
            first_k = (now, state)
        record.update(accepted_main_block=True, available_s=now, steps=state["steps"])
        decisions.append(record)
    if last_time > snapshots[-1][0]:
        snapshots.append((last_time, last))
    wall = ledger.elapsed()
    return (
        snapshots,
        first_k,
        {
            "method": name,
            "budget_s": budget,
            "actual_wall_s": wall,
            "training_steps": last["steps"] - anchor["steps"],
            "costs": dict(ledger.cost),
            "counts": dict(ledger.count),
            "decisions": decisions,
            "last_available_s": last_time,
            "timeout": terminal,
            "partial_probe_at_timeout": ledger.partial_probe,
        },
    )


def review_trace(trace, first, data, pool, budget, common_eval, deadline):
    t = monotonic()
    evaluated = {(0, 0): common_eval}

    def verify(entry):
        elapsed, state = entry
        key = (elapsed, state["steps"]) if elapsed else (0, 0)
        if key not in evaluated:
            stored = clone(data, state, "cpu")
            stored.enable_ema_eval()
            episodes = pool.rollout(stored, deadline=deadline)
            evaluated[key] = {
                "available_s": elapsed,
                "steps": state["steps"],
                "episodes": episodes,
                **metrics(episodes),
            }
        return evaluated[key]

    within = [verify(item) for item in trace]
    fixed_grid = [
        next(v for v in reversed(within) if v["available_s"] <= budget * f)
        for f in C["r0_grid_fractions"]
    ]
    fractions = C["r0_grid_fractions"]
    auc = sum(
        (end - begin) * (a["mean_success"] + b["mean_success"]) / 2
        for begin, end, a, b in zip(
            fractions, fractions[1:], fixed_grid, fixed_grid[1:]
        )
    )
    boundaries = [r["available_s"] for r in within] + [budget]
    integral = (
        sum(
            (end - begin) * r["mean_success"]
            for begin, end, r in zip(boundaries, boundaries[1:], within)
        )
        / budget
    )
    ref = verify(first) if first is not None else None
    return {
        "fixed_total_time_success": fixed_grid[-1]["mean_success"],
        "time_grid_auc": auc,
        "available_checkpoint_step_auc": integral,
        "dev_checkpoint_trace": within,
        "fixed_grid": [
            {
                "fraction": f,
                "from_model_s": r["available_s"],
                "success": r["mean_success"],
            }
            for f, r in zip(fractions, fixed_grid)
        ],
        "first_K_development": ref,
        "public_dev_evaluation_s": monotonic() - t,
        "worst_task_success": fixed_grid[-1]["worst_task_success"],
        "task_success": fixed_grid[-1]["task_success"],
    }


def compare(run_id, deadline, device="cpu"):
    profile = read(f"profile_{device}.json")
    calibration = read(f"calibration_{device}.json")
    if not calibration["complete"]:
        raise ValueError("Complete calibration and freeze a learner before comparison")
    best = calibration["selection"]
    mode, step = best["mode"], best["step"]
    start = monotonic()
    output = {
        "run_id": run_id,
        "scope": "exploratory",
        "device": device,
        "learner": best,
        "shared_method_budget_s": C["r0_method_budget_s"],
        "status": "IN_PROGRESS",
        "seeds": [],
    }
    bank = checked_banks()
    try:
        traj, extract = extract_demos(bank, deadline)
        d = DemoData(traj, mode)
        output.update(extract=extract, split=d.details, split_fingerprint=d.fingerprint)
        compare_pool = Pool(
            bank.envs,
            C["comparison_resets_after_calibration"],
            "development_comparison",
        )
        probe = Pool(bank.envs, C["selector_resets"], "probe")
        budget = C["r0_method_budget_s"]
        reserve = min(budget / 4, max(1.0, 3 * K * profile["median_steady_update_s"]))
        for seed in C["comparison_seeds"]:
            check_time(deadline)
            metadata = next(
                (
                    r["checkpoint"]
                    for r in calibration["rows"]
                    if (r["mode"], r["seed"], r["step"]) == (mode, seed, step)
                ),
                None,
            )
            path = path_for(seed, mode, step, device)
            if metadata is None:
                install_seed(seed)
                model = Learner(d, seed, device)
                while model.steps < step:
                    check_time(deadline)
                    model.update(np.full(3, 1 / 3))
                metadata = save_checkpoint(model, path)
                del model
            if sha256(path) != metadata["sha256"]:
                raise ValueError("Development checkpoint hash changed")
            anchor = torch.load(path, map_location="cpu", weights_only=False)
            seedrow = {
                "seed": seed,
                "anchor_checkpoint": metadata,
                "methods": [],
                "complete": False,
            }
            output["seeds"].append(seedrow)
            traces = []
            for method in C["r0_methods"]:
                if monotonic() + budget > deadline:
                    raise TimeoutError(
                        "Global budget cannot fit next fully funded method"
                    )
                trace, first, row = one_method(
                    method, d, anchor, device, probe, budget, reserve
                )
                seedrow["methods"].append(row)
                traces.append((trace, first))
                output["elapsed_s"] = monotonic() - start
                write(f"r0_comparison_{device}.json", output)
                print(
                    f"compared {seed} {method}: {row['training_steps']} updates, {row['actual_wall_s']:.2f}s",
                    flush=True,
                )
            # The evaluator's reset states are inaccessible until all methods
            # for this seed have finished their timed training.
            eval_start = monotonic()
            public = compare_pool.rollout(clone(d, anchor, "cpu"), deadline=deadline)
            common_eval = {
                "steps": anchor["steps"],
                "available_s": 0.0,
                "episodes": public,
                **metrics(public),
            }
            seedrow["common_public_start_s"] = monotonic() - eval_start
            seedrow["common_development_evaluation"] = common_eval
            for (trace, first), row in zip(traces, seedrow["methods"]):
                row.update(
                    review_trace(
                        trace, first, d, compare_pool, budget, common_eval, deadline
                    )
                )
                row["method_end_to_end_s"] = (
                    row["actual_wall_s"] + row["public_dev_evaluation_s"]
                )
                output["elapsed_s"] = monotonic() - start
                write(f"r0_comparison_{device}.json", output)
            seedrow["complete"] = True
            write(f"r0_comparison_{device}.json", output)
            print(
                f"seed {seed} public development complete | "
                + ", ".join(
                    f"{r['method']}={r['fixed_total_time_success']:.3f}"
                    for r in seedrow["methods"]
                ),
                flush=True,
            )
        output["status"] = "COMPLETE"
    except TimeoutError as exc:
        output.update(status="BUDGET_UNDERPOWERED", error=str(exc))
    finally:
        output["elapsed_s"] = monotonic() - start
        write(f"r0_comparison_{device}.json", output)
        bank.close()
    return output
