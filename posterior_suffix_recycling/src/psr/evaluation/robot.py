import csv
import hashlib
import json
from pathlib import Path
import time
import torch
from psr.envs.robomimic import RobotEnv
from psr.envs.chunk import execute_chunk
from psr.algorithms import fpo
from psr.algorithms.dppo import DPPO
from psr.algorithms.reinflow import ReinFlow
from psr.utils import ROOT, model_hash, sha256, json_write, rng_state, set_rng


@torch.no_grad()
def generate(policy, method, obs, generator, chain, deterministic=False):
    if isinstance(policy, (DPPO, ReinFlow)):
        trace = policy.sample(obs, generator, deterministic=deterministic)
        return trace[:, -1], trace
    if method == "fpo_adapted":
        return fpo.sample(policy, obs, generator, zero_noise=deterministic), None
    if deterministic:
        # Zero initial noise deterministic BC anchor, separate from deployed stochastic sampler.
        z = torch.zeros((len(obs), policy.H, policy.action_dim), device=obs.device)
        for l in range(chain.L):
            z = chain.mean(policy, z, obs, l)
        return z, None
    trace, _ = chain.sample(policy, obs, generator)
    return trace[:, -1], trace


def evaluate(
    policy,
    method,
    task,
    chain,
    seeds,
    path,
    steps,
    train_wall,
    device="cpu",
    deterministic=False,
    cache_initial=False,
):
    saved = rng_state()
    start = time.perf_counter()
    rows = []
    env = None
    cache_path = None
    if cache_initial and steps == 0:
        sampler = method if method.endswith("_adapted") else "strict_gaussian"
        provenance = {
            "model": model_hash(policy),
            "sampler": sampler,
            "sampler_source": sha256(__file__),
            "chain": [chain.L, chain.K, chain.sigma],
            "normalization": sha256(ROOT / "data" / task / "normalization.npz"),
            "metadata": sha256(ROOT / "configs" / f"{task}_env.json"),
            "seeds": list(seeds),
            "diagnostic": deterministic,
            "device": str(device),
        }
        key = hashlib.sha256(
            json.dumps(provenance, sort_keys=True).encode()
        ).hexdigest()
        cache_path = ROOT / "cache/robot_initial_eval" / f"{key}.json"
        if cache_path.exists():
            rows = json.loads(cache_path.read_text())["rows"]
            _write_episode_rows(path, rows)
            return sum(r["success"] for r in rows) / len(
                rows
            ), time.perf_counter() - start
    try:
        env = RobotEnv(task)
        g = torch.Generator(device=device)
        with torch.no_grad():
            for seed in seeds:
                obs = env.reset(seed)
                g.manual_seed(seed + 9000000)
                done = False
                success = False
                n = 0
                reward = 0.0
                while not done:
                    o = torch.tensor(obs, device=device).unsqueeze(0)
                    action, _ = generate(policy, method, o, g, chain, deterministic)
                    r = execute_chunk(env, action[0].cpu().numpy(), chain.K)
                    n += r.kappa
                    reward += r.reward
                    obs = r.observation
                    done = r.terminated or r.truncated
                    success |= r.chunk_any_success
                rows.append(
                    {
                        "primitive_env_steps": steps,
                        "train_wall_seconds": train_wall,
                        "seed": seed,
                        "success": int(success),
                        "episode_steps": n,
                        "chunk_discounted_reward_sum": reward,
                        "deterministic": deterministic,
                        "sampler_diagnostic": (
                            "fpo_zero_initial_noise"
                            if method == "fpo_adapted" and deterministic
                            else "configured_sampler"
                        ),
                    }
                )
        if cache_path is not None:
            json_write(cache_path, {"provenance": provenance, "rows": rows})
        _write_episode_rows(path, rows)
        return sum(r["success"] for r in rows) / len(rows), time.perf_counter() - start
    finally:
        if env is not None:
            env.close()
        set_rng(saved)


def _write_episode_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    has_header = path.exists() and path.stat().st_size > 0
    if has_header:
        with path.open(newline="") as file:
            fields = next(csv.reader(file))
    else:
        fields = list(rows[0])
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        if not has_header:
            writer.writeheader()
        writer.writerows(rows)
