"""Thin adapters around the external, unmodified seohongpark/fql checkout."""

from functools import partial
import os
from pathlib import Path
import sys
import time

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np

from steering import guided_action, schedule

FQL = Path(os.getenv("FQL_REPO_DIR", "fql")).resolve()
if not (FQL / "agents/fql.py").is_file():
    raise RuntimeError("Set FQL_REPO_DIR to your seohongpark/fql checkout")
sys.path.insert(0, str(FQL))
from agents import fql, sac  # noqa: E402


def create_agent(seed, offline, cfg, rlpd=False):
    module = sac if rlpd else fql
    config = module.get_config()
    config.batch_size = cfg.batch_size
    if cfg.smoke:
        config.actor_hidden_dims = config.value_hidden_dims = (32, 32)
    if not rlpd:
        config.alpha = cfg.alpha
    cls = sac.SACAgent if rlpd else fql.FQLAgent
    return cls.create(seed, offline["observations"][:1], offline["actions"][:1], config)


def atomic_write(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


@partial(jax.jit, static_argnames=("count",))
def offline_block(agent, data, key, count):
    def step(state, _):
        idx = jax.random.randint(jax.random.fold_in(key, state.network.step),
                                 (state.config["batch_size"],), 0, len(data["rewards"]))
        batch = jax.tree.map(lambda x: x[idx], data)
        state, info = state.update(batch)
        return state, (info["actor/actor_loss"], info["critic/critic_loss"])

    trained, losses = jax.lax.scan(step, agent, None, length=count)
    return trained, jnp.mean(jnp.stack(losses), axis=1)


def pretrain(seed, offline, data, cfg, directory):
    agent = create_agent(seed, offline, cfg)
    checkpoint = directory / f"offline-{seed}.msgpack"
    if checkpoint.exists():
        agent = flax.serialization.from_bytes(agent, checkpoint.read_bytes())
        agent = jax.device_put(agent)
    steps = int(agent.network.step) - 1
    key = jax.random.fold_in(jax.random.PRNGKey(seed), 419)
    start = time.monotonic()
    while steps < cfg.offline_steps:
        count = min(1000, cfg.offline_steps - steps)
        agent, losses = offline_block(agent, data, key, count)
        if not np.isfinite(np.asarray(losses)).all():
            raise FloatingPointError(f"Non-finite offline losses for {seed} at {steps}")
        steps += count
        print(f"offline seed={seed} step={steps} loss={np.asarray(losses)} "
              f"elapsed={time.monotonic()-start:.1f}s", flush=True)
        if steps % 10000 == 0 or steps == cfg.offline_steps:
            atomic_write(checkpoint, flax.serialization.to_bytes(agent))
    return agent


@jax.jit
def update(agent, batch):
    proposed, info = agent.update(batch)
    return proposed, info["critic/critic_loss"] + info["actor/actor_loss"]


def snr_scale(delta):
    return jnp.clip(jnp.mean(delta) / (jnp.std(delta) + 1e-6), 0.05, 1.0)


@jax.jit
def snr_update(agent, batch):
    """Scale the one-step actor's Adam displacement, leaving FQL's BC alpha unchanged."""
    proposed, loss = update(agent, batch)
    obs = batch["observations"]
    noises = jax.random.normal(jax.random.fold_in(agent.rng, 73), batch["actions"].shape)
    actor = agent.network.select("actor_onestep_flow")
    critic = agent.network.select("critic")
    a = jnp.clip(actor(obs, noises), -1, 1)
    bc = agent.compute_flow_actions(obs, noises)
    delta = (critic(obs, actions=a) - critic(obs, actions=bc)).mean(axis=0)
    scale = snr_scale(delta)
    name = "modules_actor_onestep_flow"
    params = dict(proposed.network.params)
    params[name] = jax.tree.map(lambda old, new: old + scale * (new - old),
                                agent.network.params[name], params[name])
    return proposed.replace(network=proposed.network.replace(params=params)), loss, scale


@jax.jit
def blend(candidates, weights):
    """Average candidate parameters and Adam moments after equal update counts."""
    def combine(*values):
        if not jnp.issubdtype(values[0].dtype, jnp.inexact):
            return values[0]  # Shared RNG keys and integer optimizer counters.
        return sum(w * v for w, v in zip(weights, values))

    return jax.tree.map(combine, *candidates)


@jax.jit
def _guided(agent, obs, key, previous, sched, strength, cost):
    noise = jax.random.normal(jax.random.split(key)[0], previous.shape)
    return guided_action(agent, obs, noise, previous, sched, strength, cost)


class Policy:
    def __init__(self, method, cfg):
        self.steer = method.endswith("Steering") or method == "ECS-Steering-RSI"
        self.cost = 0.0 if method == "Uniform-Q-Steering" else cfg.cost
        self.strength = cfg.strength
        self.sched = schedule(10, cfg.omega if method == "ECS-Steering-RSI" else 0)

    def __call__(self, agent, obs, key, previous):
        if self.steer:
            action = _guided(agent, obs, key, previous, self.sched, self.strength, self.cost)
        else:
            action = agent.sample_actions(obs, seed=key)
        return np.asarray(action)
