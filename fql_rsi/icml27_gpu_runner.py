"""Run the reconstructed FQL studies on the state-based OGBench Cube task."""

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess

import jax

from cube import DATASETS, World, load_data
from experiment import METHODS, evaluate, run_method
from report import render
from training import FQL, Policy, atomic_write, pretrain

UPSTREAM = "e8cd16eb490332924dfa2492097219f181765933"
TASK = "cube-single-play-singletask-task1-v0"


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env_name", choices=[TASK], default=TASK)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    p.add_argument("--offline_steps", type=int)
    p.add_argument("--n_gens", type=int, default=5)
    p.add_argument("--online_steps_per_gen", type=int)
    p.add_argument("--eval_episodes", type=int)
    p.add_argument("--selection_episodes", type=int)
    p.add_argument("--selection_noise", type=float, default=5.0)
    p.add_argument("--half_life", type=float, default=500)
    p.add_argument("--alpha", type=float, default=300.0)
    p.add_argument("--cost", type=float, default=0.2)
    p.add_argument("--strength", type=float, default=0.1)
    p.add_argument("--omega", type=float, default=3.0)
    p.add_argument("--smoke", action="store_true", help="Small CPU integration test, no performance claims")
    p.add_argument("--output_dir", type=Path)
    cfg = p.parse_args()
    cfg.candidates = 5
    cfg.batch_size = 16 if cfg.smoke else 256
    cfg.horizon = 8 if cfg.smoke else 200
    for name, small, full in [("offline_steps", 10, 200000), ("online_steps_per_gen", 5, 1000),
                              ("eval_episodes", 1, 10), ("selection_episodes", 2, 6)]:
        if getattr(cfg, name) is None:
            setattr(cfg, name, small if cfg.smoke else full)
    if (min(cfg.n_gens, cfg.offline_steps, cfg.eval_episodes, cfg.selection_episodes,
            cfg.online_steps_per_gen, cfg.half_life, cfg.alpha) <= 0
            or min(cfg.selection_noise, cfg.omega, cfg.strength, cfg.cost) < 0
            or cfg.online_steps_per_gen % cfg.candidates
            or len(set(cfg.seeds)) != len(cfg.seeds)
            or not all(0 <= seed < 2**32 for seed in cfg.seeds)):
        p.error("Check positive budgets, online steps divisible by K=5, and unique uint32 seeds")
    directory = cfg.output_dir or Path("smoke" if cfg.smoke else ".")
    del cfg.output_dir
    return cfg, directory


def provenance(cfg):
    revision = subprocess.check_output(["git", "-C", FQL, "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM or subprocess.check_output(
            ["git", "-C", FQL, "status", "--porcelain", "--", "agents", "utils"]):
        raise RuntimeError(f"Use a clean FQL checkout at {UPSTREAM}")
    backend = jax.default_backend()
    if backend != ("cpu" if cfg.smoke else "gpu"):
        raise RuntimeError("Use JAX_PLATFORMS=cpu for --smoke. Full experiments require a GPU.")
    code = Path(__file__).resolve().parent
    return {
        "config": vars(cfg), "methods": METHODS, "backend": backend,
        "device": jax.devices()[0].device_kind, "fql_commit": revision,
        "implementation": "reconstructed from text, not the original Canvas runner",
        "dataset_sha256": DATASETS,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(code.glob("*.py")) if not p.name.startswith("test_")},
        "versions": {k: importlib.metadata.version(k) for k in
                     ("jax", "jaxlib", "flax", "optax", "numpy", "ogbench", "gymnasium", "mujoco")},
    }


def save(path, data):
    atomic_write(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def run(cfg, directory):
    meta = provenance(cfg)
    store = directory / "checkpoints"
    store.mkdir(exist_ok=True)
    progress = store / "progress.json"
    result = directory / ("smoke.json" if cfg.smoke else "icml27_gpu_results.json")
    report = directory / ("smoke.md" if cfg.smoke else "icml27_gpu_report.md")
    if progress.exists():
        data = json.loads(progress.read_text())
        if any(data.get(k) != v for k, v in meta.items()):
            raise RuntimeError("Incompatible run directory. Choose a new --output_dir.")
    else:
        if result.exists() or report.exists() or any(store.glob("*.msgpack")):
            raise FileExistsError("Choose a fresh --output_dir to avoid overwriting results")
        data = dict(meta, complete=False, runs=[], offline_evaluations=[])
        save(progress, data)

    done = {(r["seed"], r["suite"], r["method"]) for r in data["runs"]}
    offline = load_data(cfg.env_name, os.getenv("OGBENCH_DATASET_DIR", "~/.ogbench/data"))
    data["offline_transitions"] = len(offline["rewards"])
    device_data = jax.device_put(offline)
    train, evaluation = World(cfg.env_name), World(cfg.env_name)
    try:
        for seed in cfg.seeds:
            plan = [(s, m) for s, names in METHODS.items() for m in names if (seed, s, m) not in done]
            if not plan:
                continue
            initial = pretrain(seed, offline, device_data, cfg, store)
            if not any(r["seed"] == seed for r in data["offline_evaluations"]):
                evaluation.set_mass(1.0)
                metrics = evaluate(evaluation, initial, Policy("FQL-Online", cfg), cfg, seed, 0)
                data["offline_evaluations"].append(dict(seed=seed, **metrics))
                save(progress, data)
            for suite, method in plan:
                row = run_method(initial, offline, train, evaluation, seed, suite, method, cfg)
                data["runs"].append(row)
                save(progress, data)
    finally:
        train.close()
        evaluation.close()
    data["complete"] = True
    summary = render(data)
    save(result, data)
    atomic_write(report, summary.encode())
    print(f"Finished {len(data['runs'])} runs. Saved {result} and {report}", flush=True)


if __name__ == "__main__":
    args, target = parse()
    target.mkdir(parents=True, exist_ok=True)
    with (target / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, target)
