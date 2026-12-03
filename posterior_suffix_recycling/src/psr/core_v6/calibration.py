from itertools import product
from time import monotonic

import numpy as np
import torch

from psr.core_v5.bc import install_seed
from psr.core_v5.experiment import metrics
from psr.utils import ROOT, sha256

from .common import C, check_time, write
from .libero import (
    MODES,
    TASKS,
    DemoData,
    Learner,
    Pool,
    checked_banks,
    clone,
    extract_demos,
    replay_demos,
)

CKPT = ROOT / "checkpoints/core_v6"


def path_for(seed, mode, step, device="cpu"):
    return CKPT / f"{device}_{seed}_{mode}_{step}.pt"


def save_checkpoint(model, path):
    CKPT.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(model.snapshot(), temp)
    temp.replace(path)
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}


def profile(run_id, deadline, device):
    started = monotonic()
    bank = checked_banks()
    try:
        data, extraction = extract_demos(bank, deadline)
        data = DemoData(data, "rolling_privileged")
        install_seed(C["calibration_seeds"][0])
        model = Learner(data, C["calibration_seeds"][0], device)
        uniform = np.full(3, 1 / 3)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        warm = []
        for _ in range(12):
            start = monotonic()
            model.update(uniform)
            model.synchronize()
            warm.append(monotonic() - start)
        t = monotonic()
        state = model.snapshot()
        del model
        copied = clone(data, state, device)
        copied.synchronize()
        clone_seconds = monotonic() - t
        rows = Pool(bank.envs, C["calibration_resets"], "profile").rollout(
            copied, C["calibration_resets"][:1], deadline
        )
        peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
        del copied
        report = {
            "run_id": run_id,
            "device": device,
            "extract": extraction,
            "cold_and_steady_updates_seconds": warm,
            "median_steady_update_s": float(np.median(warm[2:])),
            "snapshot_restore_s": clone_seconds,
            "episodes": rows,
            "cuda_peak_bytes": peak,
            "elapsed_s": monotonic() - started,
        }
    finally:
        bank.close()
    started_replay = monotonic()
    report["demonstration_replay"] = replay_demos(deadline)
    report["demonstration_replay_s"] = monotonic() - started_replay
    write(f"profile_{device}.json", report)
    print(
        f"profile {device} {report['median_steady_update_s']:.5f}s/update; demo success "
        f"{sum(r['simulator_success'] for r in report['demonstration_replay'])}/{len(report['demonstration_replay'])}",
        flush=True,
    )
    return report


def calibrate(run_id, deadline, device="cpu"):
    bank = checked_banks()
    output = {
        "run_id": run_id,
        "device": device,
        "scope": "exploratory",
        "complete": False,
        "rows": [],
    }
    started = monotonic()
    try:
        trajectory, extraction = extract_demos(bank, deadline)
        output["extraction"] = extraction
        calib = Pool(bank.envs, C["calibration_resets"], "calibration")
        for mode, seed in product(MODES, C["calibration_seeds"]):
            d = DemoData(trajectory, mode)
            install_seed(seed)
            model = Learner(d, seed, device)
            cumulative_train = 0.0
            for endpoint in C["calibration_steps"]:
                t = monotonic()
                while model.steps < endpoint:
                    check_time(deadline)
                    model.update(np.full(3, 1 / 3))
                model.synchronize()
                cumulative_train += monotonic() - t
                checkpoint = save_checkpoint(
                    model, path_for(seed, mode, endpoint, device)
                )
                val = model.validation()
                episodes = calib.rollout(model, deadline=deadline)
                record = {
                    "mode": mode,
                    "seed": seed,
                    "step": endpoint,
                    "checkpoint": checkpoint,
                    "train_s_cumulative": cumulative_train,
                    "validation_mse": dict(zip(TASKS, val.tolist())),
                    "split_fingerprint": d.fingerprint,
                    "episodes": episodes,
                    **metrics(episodes),
                }
                output["rows"].append(record)
                output["elapsed_s"] = monotonic() - started
                write(f"calibration_{device}.json", output)
                print(
                    f"calibration {mode} {seed} {endpoint}: {record['mean_success']:.3f}",
                    flush=True,
                )
            del model
        configurations = []
        for mode, endpoint in product(MODES, C["calibration_steps"]):
            matched = [
                r for r in output["rows"] if (r["mode"], r["step"]) == (mode, endpoint)
            ]
            configurations.append(
                {
                    "mode": mode,
                    "step": endpoint,
                    "mean_success": float(
                        np.mean([r["mean_success"] for r in matched])
                    ),
                }
            )
        best = max(
            configurations,
            key=lambda item: (
                item["mean_success"],
                -item["step"],
                -MODES.index(item["mode"]),
            ),
        )
        output.update(
            complete=True,
            selection=best,
            configurations=configurations,
            elapsed_s=monotonic() - started,
        )
    except TimeoutError as exc:
        output.update(error=str(exc), elapsed_s=monotonic() - started)
        raise
    finally:
        write(f"calibration_{device}.json", output)
        bank.close()
    return output
