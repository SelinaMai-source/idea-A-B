"""Native SB3 PPO positive control on Gymnasium's Pendulum-v1."""

from dataclasses import asdict
import inspect
import json
import sys
from time import monotonic, perf_counter

import gymnasium as gym
import numpy as np

from psr.cpu_gate_v3.neural import pendulum_obs, pendulum_step
from psr.utils import model_hash, sha256

from .common import C, CACHE, OUT, atomic_json, digest, machine, source

P = C["pendulum"]


def upstream():
    path = CACHE / "dependencies"
    if str(path) not in sys.path:
        sys.path.append(str(path))
    import stable_baselines3 as sb3
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm

    if sb3.__version__ != P["sb3_version"]:
        raise ValueError("SB3 version differs from the protocol")
    return (
        sb3.PPO,
        make_vec_env,
        {
            "version": sb3.__version__,
            "commit": P["sb3_sha"],
            "ppo_sha256": sha256(inspect.getfile(sb3.PPO)),
            "rollout_source_sha256": sha256(inspect.getfile(OnPolicyAlgorithm)),
        },
    )


def evaluation(model, pool):
    env = gym.make("Pendulum-v1")
    try:
        seeds = range(pool, pool + P["episodes"])
        states = []
        for seed in seeds:
            env.reset(seed=seed)
            states.append(env.unwrapped.state.copy())
        states = np.asarray(states)
        score = np.zeros(len(states))
        for _ in range(env.spec.max_episode_steps):
            action, _ = model.predict(pendulum_obs(states), deterministic=True)
            states, reward = pendulum_step(states, action[:, 0])
            score += reward
        return dict(
            return_mean=float(score.mean()),
            episode_return_se=float(score.std(ddof=1) / len(score) ** 0.5),
        )
    finally:
        env.close()


def run(spec, deadline):
    begun = perf_counter()
    PPO, make_env, upstream_info = upstream()
    seed = spec.seed + C["seed_offsets"]["train"]
    env = make_env("Pendulum-v1", n_envs=P["n_envs"], seed=seed)
    try:
        model = PPO("MlpPolicy", env, seed=seed, device="cpu", **P["settings"])
        provenance = dict(
            config=asdict(spec),
            source_sha256=source(spec.task),
            machine=machine(),
            upstream=upstream_info,
            init_sha256=model_hash(model.policy),
            env_code_sha256=sha256(inspect.getfile(type(env.envs[0].unwrapped))),
            eval_seeds=list(range(spec.eval_seed, spec.eval_seed + P["episodes"])),
            algorithm=P["settings"],
            normalized_advantage=True,
            observation_normalization=False,
            reward_normalization=False,
            action="latent unbounded Gaussian, then official torque limits via SB3 execution clipping",
        )
        fingerprint = digest(provenance)
        run_id = f"{spec.key}-{fingerprint[:16]}"
        path = OUT / "runs" / f"{run_id}.json"
        if path.exists():
            record = json.loads(path.read_text())
            if digest(record["metadata"]) != fingerprint:
                raise ValueError("Pendulum cache fingerprint mismatch")
            if record["status"] == "COMPLETE":
                return record
        initial_seconds = perf_counter() - begun
        train_seconds = eval_seconds = 0.0

        def observe():
            nonlocal eval_seconds
            mark = perf_counter()
            row = evaluation(model, spec.eval_seed)
            eval_seconds += perf_counter() - mark
            return dict(
                interactions=model.num_timesteps,
                training_seconds=train_seconds,
                return_mean=row["return_mean"],
                episode_return_se=row["episode_return_se"],
                action_std=float(model.policy.log_std.detach().exp().mean()),
            )

        curve = [observe()]
        block = P["settings"]["n_steps"] * P["n_envs"]
        if spec.budget % block:
            raise ValueError("Pendulum budget must contain whole SB3 rollouts")
        error = None
        try:
            while model.num_timesteps < spec.budget and monotonic() < deadline:
                mark = perf_counter()
                model.learn(total_timesteps=block, reset_num_timesteps=False)
                train_seconds += perf_counter() - mark
                if (
                    model.num_timesteps % P["eval_interval"] == 0
                    or model.num_timesteps == spec.budget
                ):
                    curve.append(observe())
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        if curve[-1]["interactions"] != model.num_timesteps and error is None:
            curve.append(observe())
        complete = model.num_timesteps == spec.budget and error is None
        return_auc = (
            float(
                np.trapz(
                    [r["return_mean"] for r in curve],
                    [r["interactions"] for r in curve],
                )
                / spec.budget
            )
            if complete
            else None
        )
        row = dict(
            id=run_id,
            fingerprint=fingerprint,
            metadata=provenance,
            config=asdict(spec),
            status="COMPLETE" if complete else "FAILED" if error else "INCOMPLETE",
            error=error,
            curve=[
                {k: v for k, v in r.items() if k != "return_mean"}
                | {"return": r["return_mean"]}
                for r in curve
            ],
            auc=return_auc,
            initial_return=curve[0]["return_mean"],
            initial_success=None,
            final_return=curve[-1]["return_mean"],
            final_success=None,
            training_seconds=train_seconds,
            evaluation_seconds=eval_seconds,
            initialization_seconds=initial_seconds,
            warmup_seconds=0.0,
            bc_seconds=0.0,
            bc_sha256=None,
            end_to_end_seconds=perf_counter() - begun,
            interactions=model.num_timesteps,
            diagnostics={},
            update_diagnostics=[],
            cutoff=None,
            segments=1,
        )
        atomic_json(path, row)
        return row
    finally:
        env.close()
