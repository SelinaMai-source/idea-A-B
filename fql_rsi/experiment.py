"""Paired evaluation and online adaptation for the three reconstructed studies."""

import numpy as np

from replay import Replay
from ssor import weights
from training import Policy, blend, create_agent, snr_update, update

MIXERS = ["Equal-Weight-RSI", "Greedy-RSI", "SSOR-RSI"]
METHODS = {
    "drift": ["FQL-Online", "RLPD-Balanced", "FQL-Balanced", "SNR-Only", "SNR-Decay-RSI"],
    "stationary": ["FQL-Online", "Action-Penalty-FQL", "Uniform-Q-Steering",
                   "Uniform-Cost-Steering", "ECS-Steering-RSI", *MIXERS],
}


def mass_factor(suite, generation):
    if suite == "stationary" or generation < 2:
        return 1.0
    return 1.5 if generation < 4 else 0.7


def random_stream(seed, generation, stream, index=0):
    return np.random.default_rng([seed, generation, stream, index])


def action_key(rng):
    return rng.integers(0, 2**32, size=2, dtype=np.uint32)


def evaluate(world, agent, policy, cfg, seed, generation, selection=False):
    rows = []
    count = cfg.selection_episodes if selection else cfg.eval_episodes
    for episode in range(count):
        rng = random_stream(seed, generation, 11 if selection else 12, episode)
        env_seed = int(rng.integers(2**31))
        obs = world.reset(env_seed)
        previous = np.zeros(5, dtype=np.float32)
        total, success, jitter = 0.0, False, []
        for step in range(cfg.horizon):
            action = policy(agent, obs, action_key(rng), previous)
            obs, reward, terminal, truncated, achieved = world.step(action)
            total += reward
            success |= achieved
            if step:
                jitter.append(float(np.mean(np.square(action - previous))))
            previous = action
            if terminal or truncated:
                break
        rows.append(dict(env_seed=env_seed, length=step + 1, **{
            "return": total, "success": int(success),
            "jitter": float(np.mean(jitter)) if jitter else 0.0,
        }))
    return {**{k: float(np.mean([row[k] for row in rows]))
               for k in ("return", "success", "jitter")}, "episodes": rows}


def select_candidates(parent, replay, policy, evaluation, seed, generation, method, cfg):
    candidates, returns = [], []
    for branch in range(cfg.candidates):
        rng = random_stream(seed, generation, 13, branch)
        agent = parent
        for _ in range(cfg.online_steps_per_gen // cfg.candidates):
            agent, loss = update(agent, replay.sample(rng, cfg.batch_size, balanced=True))
        if not np.isfinite(float(loss)):
            raise FloatingPointError("Non-finite candidate update")
        candidates.append(agent)
        stats = evaluate(evaluation, agent, policy, cfg, seed, generation, selection=True)
        returns.append([episode["return"] for episode in stats["episodes"]])
    raw = np.asarray(returns).T
    noisy = raw + random_stream(seed, generation, 14).normal(0, cfg.selection_noise, raw.shape)
    mix = weights(noisy, method)
    merged = blend(tuple(candidates), mix.astype(np.float32))
    return merged, {"weights": mix.tolist(), "selection_returns": raw.tolist(),
                    "selection_noisy": noisy.tolist()}


def run_method(initial, offline, train, evaluation, seed, suite, method, cfg):
    policy = Policy(method, cfg)
    agent = create_agent(seed, offline, cfg, rlpd=True) if method == "RLPD-Balanced" else initial
    replay = Replay(offline, cfg.n_gens * cfg.online_steps_per_gen)
    balanced = suite == "drift" and method != "FQL-Online"
    half_life = cfg.half_life if method == "SNR-Decay-RSI" else None
    rows = []
    for gen in range(1, cfg.n_gens + 1):
        mass = mass_factor(suite, gen)
        train.set_mass(mass)
        evaluation.set_mass(mass)
        actions = random_stream(seed, gen, 1)
        resets = random_stream(seed, gen, 2)
        samples = random_stream(seed, gen, 3)
        scales, extra = [], {}
        done = True
        for _ in range(cfg.online_steps_per_gen):
            if done:
                obs = train.reset(int(resets.integers(2**31)))
                previous = np.zeros(5, dtype=np.float32)
            action = policy(agent, obs, action_key(actions), previous)
            next_obs, reward, terminal, truncated, _ = train.step(action)
            replay.add(obs, action, reward, terminal, next_obs)
            previous, obs, done = action, next_obs, terminal or truncated
            if method in MIXERS:
                continue  # Collect from the frozen parent, then split updates over K branches.
            batch = replay.sample(samples, cfg.batch_size, balanced, half_life)
            if method == "Action-Penalty-FQL":
                batch["rewards"] -= 0.5 * cfg.cost * np.square(batch["actions"]).sum(axis=-1)
            if method.startswith("SNR-"):
                agent, loss, scale = snr_update(agent, batch)
                scales.append(float(scale))
            else:
                agent, loss = update(agent, batch)
            if not np.isfinite(float(loss)):
                raise FloatingPointError(f"Non-finite loss for {method} at {replay.size}")
        if method in MIXERS:
            agent, extra = select_candidates(agent, replay, policy, evaluation, seed, gen, method, cfg)
        if scales:
            extra["mean_actor_step_fraction"] = float(np.mean(scales))
        metrics = evaluate(evaluation, agent, policy, cfg, seed, gen)
        rows.append(dict(generation=gen, mass_factor=mass, cube_mass_kg=float(train.body.mass[0]),
                         **extra, **metrics))
        print(f"{seed} {suite} {method} gen={gen} return={metrics['return']:.3f} "
              f"success={metrics['success']:.2f}", flush=True)
    return dict(seed=seed, suite=suite, method=method, generations=rows)
