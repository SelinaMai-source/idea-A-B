"""Resource profile and independent development checkpoints."""

import importlib.metadata as metadata
import platform
import sys
from time import monotonic

import numpy as np
import torch

from psr.utils import ROOT, sha256

from .bc import EnvironmentPool, Trainer, clone_trainer, install_seed
from .common import C, CKPT, UPSTREAMS, source, write
from .robot import Demonstrations, Environments


def runtime():
    packages = (
        "torch",
        "numpy",
        "h5py",
        "robosuite",
        "robomimic",
        "mujoco",
        "gym",
        "PyYAML",
    )
    cuda = torch.cuda.is_available()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "packages": {p: metadata.version(p) for p in packages},
        "cuda_available": cuda,
        "torch_cuda_build": torch.version.cuda,
        "mps_available": torch.backends.mps.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if cuda else None,
    }


def pool(envs, kind):
    return EnvironmentPool(envs.envs, envs.pools[kind], kind)


def metrics(rows):
    tasks = sorted({row["task"] for row in rows})
    rate = {
        task: float(np.mean([r["success"] for r in rows if r["task"] == task]))
        for task in tasks
    }
    return {
        "mean_success": float(np.mean(list(rate.values()))),
        "worst_task_success": min(rate.values()),
        "task_success": rate,
    }


def tag(device, backend):
    return f"{device}_{backend}"


def anchor_file(device, backend, steps):
    return CKPT / f"{tag(device, backend)}_{C['development_seed']}_{steps}.pt"


def profile(data, envs, backend, device, deadline=None):
    seed = C["development_seed"]
    model = Trainer(data, seed, device)
    mix = np.full(model.ngroups, 1 / model.ngroups)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    loss = model.update(mix)
    model.synchronize()
    update_seconds = monotonic() - start
    steady = []
    for _ in range(5):
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError("Profile update deadline reached")
        start = monotonic()
        model.update(mix)
        model.synchronize()
        steady.append(monotonic() - start)
    update_typical = float(np.median(steady))
    start = monotonic()
    state = model.snapshot()
    del model
    clone = clone_trainer(data, state, device)
    clone.synchronize()
    clone_seconds = monotonic() - start
    reset_pool = pool(envs, "anchor")
    ids = reset_pool.indices[: C["profile_rollout_count"]]
    rows = reset_pool.rollout(clone, ids, deadline)
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    del clone
    episode = float(np.mean([row["seconds"] for row in rows]))
    estimated = C["K"] * update_typical + clone_seconds
    absolute_budget = 6 * C["costed_pilot_seconds_per_method"]
    groups = len(data.tasks)
    arms = groups + (groups * (groups - 1) // 2 if groups > 2 else 0) + 1
    mechanism_episodes = groups * (
        (groups + 1) * C["calibration_per_task"]
        + arms * C["selection_rollout_batches"][0]
    )
    mechanism_seconds = (arms + 2 * groups) * estimated + mechanism_episodes * episode
    public_seconds_upper_estimate = (
        6 * 5 * groups * C["public_final_episodes"] * episode
    )
    return {
        "status": "MEASURED",
        "device": device,
        "backend": backend,
        "seed": seed,
        "torch_threads": C["torch_threads"],
        "updates_profiled": 1 + len(steady),
        "training_loss_first": loss,
        "seconds_per_update_first": update_seconds,
        "seconds_per_update_steady_median": update_typical,
        "steady_update_seconds": steady,
        "clone_snapshot_and_restore_seconds": clone_seconds,
        "seconds_per_episode_including_reset": episode,
        "episodes": rows,
        "cuda_peak_allocated_bytes": peak,
        "estimated_k_updates_and_clone_seconds": estimated,
        "projected_mechanism_seconds": mechanism_seconds,
        "pilot_main_allocation_seconds": absolute_budget,
        "projected_pilot_public_seconds_using_profile_episode_time": public_seconds_upper_estimate,
        "projected_pilot_seconds_excluding_anchor_setup": mechanism_seconds
        + absolute_budget
        + public_seconds_upper_estimate,
        "public_evaluation_time_not_in_method_allocation": True,
    }


def run_anchor(backend, device, *, profile_only=False, deadline=None):
    started = monotonic()
    env = runtime()
    seed = C["development_seed"]
    install_seed(seed)
    data = Demonstrations(backend)
    bank = Environments(backend)
    ident = tag(device, backend)
    sources = source()
    manifest = {
        "runtime": env,
        "upstreams": UPSTREAMS,
        "backend": backend,
        "device": device,
        "seed": seed,
        "source_sha256": sources,
        "split_sha256": data.fingerprint,
        "data": data.details,
        "init_reset_pools": bank.pools,
        "simulator_files": {
            task: item.fingerprints for task, item in zip(data.tasks, bank.envs)
        },
        "checkpoints": [],
    }
    if backend == "libero_goal":
        manifest["libero_addon_requirements"] = (
            (ROOT / "configs/core_v5/libero_requirements.txt").read_text().splitlines()
        )
        manifest["libero_data_revision"] = C["libero_data_revision"]
    try:
        measured = profile(data, bank, backend, device, deadline)
        report = {"runtime": env, "profile": measured, "source_sha256": source()}
        if device == "cpu":
            report["gpu_profile_status"] = (
                "NOT_REQUESTED" if env["cuda_available"] else "GPU_NOT_RUN"
            )
            report["gpu_measurements"] = None
        write(
            "RESOURCE_PROFILE.json"
            if device == "cpu"
            else "RESOURCE_PROFILE_cuda.json",
            report,
        )
        manifest_name = (
            f"manifest_{ident}{'_profile_only' if profile_only else ''}.json"
        )
        write(manifest_name, manifest)
        print(
            f"{ident} profile complete, {measured['seconds_per_episode_including_reset']:.3f} s/episode",
            flush=True,
        )
        if profile_only:
            return
        install_seed(seed)
        model = Trainer(data, seed, device)
        mix = np.full(model.ngroups, 1 / model.ngroups)
        checkpoint_steps = C[
            "anchor_checkpoints"
            if backend == "libero_goal"
            else "fallback_anchor_checkpoints"
        ]
        ids = bank.pools["anchor"][: C["anchor_rollouts"]]
        evaluations = []
        selected = None
        train_losses = []
        train_seconds = 0.0
        CKPT.mkdir(parents=True, exist_ok=True)
        for endpoint in checkpoint_steps:
            start = monotonic()
            while model.steps < endpoint:
                if deadline is not None and monotonic() >= deadline:
                    raise TimeoutError("Development anchor deadline reached")
                train_losses.append(model.update(mix))
            model.synchronize()
            train_seconds += monotonic() - start
            path = anchor_file(device, backend, endpoint)
            temporary = path.with_suffix(".pt.tmp")
            torch.save(model.snapshot(), temporary)
            temporary.replace(path)
            sha = sha256(path)
            manifest["checkpoints"].append(
                {
                    "file": str(path.relative_to(ROOT)),
                    "sha256": sha,
                    "steps": endpoint,
                    "source_sha256": sources,
                }
            )
            write(manifest_name, manifest)
            val = model.validation()
            resets = pool(bank, "anchor")
            rows = resets.rollout(model, ids, deadline)
            row = {
                "step": endpoint,
                "seed": seed,
                "device": device,
                "backend": backend,
                "train_seconds_cumulative": train_seconds,
                "validation_mse": dict(zip(data.tasks, val.tolist())),
                "recent_training_mse": float(np.mean(train_losses[-100:]))
                if train_losses
                else None,
                "episodes": rows,
                "checkpoint_sha256": sha,
                **metrics(rows),
            }
            evaluations.append(row)
            low, high = C["usable_anchor_mean_interval"]
            learned = endpoint > 0 and float(val.mean()) < float(
                np.mean(list(evaluations[0]["validation_mse"].values()))
            )
            if selected is None and learned and low <= row["mean_success"] <= high:
                selected = endpoint
            report = {
                "status": "HEADROOM_ONLY" if selected is not None else "NO_HEADROOM",
                "selected_step": selected,
                "measurements": evaluations,
                "scope": "one development training seed; disjoint anchor reset pool",
                "end_to_end_seconds": monotonic() - started,
            }
            write(f"anchor_{ident}.json", report)
            print(
                f"{ident} step {endpoint} val {val.mean():.5f}, success {row['mean_success']:.3f}",
                flush=True,
            )
            if selected is not None:
                break
        return report
    finally:
        bank.close()
