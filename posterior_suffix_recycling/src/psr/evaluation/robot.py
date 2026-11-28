import csv
import time
import torch
from psr.envs.robomimic import RobotEnv
from psr.envs.chunk import execute_chunk
from psr.algorithms import fpo
from psr.algorithms.dppo import DPPO
from psr.algorithms.reinflow import ReinFlow
from psr.utils import rng_state, set_rng


@torch.no_grad()
def generate(policy, method, obs, generator, chain, deterministic=False):
    if isinstance(policy, (DPPO, ReinFlow)):
        trace = policy.sample(obs, generator, deterministic=deterministic)
        return trace[:, -1], trace
    if method == "fpo_adapted":
        return fpo.sample(policy, obs, generator), None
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
):
    saved = rng_state()
    start = time.perf_counter()
    rows = []
    env = None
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
                    success |= r.info.get("success", False)
                rows.append(
                    {
                        "primitive_env_steps": steps,
                        "train_wall_seconds": train_wall,
                        "seed": seed,
                        "success": int(success),
                        "episode_steps": n,
                        "chunk_discounted_reward_sum": reward,
                        "deterministic": deterministic,
                    }
                )
        path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.exists()
        with open(path, "a") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if not exists:
                w.writeheader()
            w.writerows(rows)
        return sum(r["success"] for r in rows) / len(rows), time.perf_counter() - start
    finally:
        if env is not None:
            env.close()
        set_rng(saved)
