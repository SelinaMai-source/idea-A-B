"""Euler integration of the FQL BC flow with per-step critic guidance."""

import jax
import jax.numpy as jnp
import numpy as np


def schedule(steps, omega):
    """Return weights on the left Euler grid t_i = i / steps.

    omega=0 selects the uniform control. For omega>0 the weights are
    sinh(omega * (1 - t_i)) divided by their discrete mean. Both controls
    have the same coefficient budget sum_i strength * weight_i / steps.
    The realized impulse depends on gradients along the trajectory.
    """
    if not isinstance(steps, (int, np.integer)) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if not np.isfinite(omega) or omega < 0:
        raise ValueError("omega must be finite and nonnegative")
    if omega == 0:
        return np.ones(steps, dtype=np.float32)
    t = np.arange(steps, dtype=np.float64) / steps
    # Cancel the common exp(omega)/2 factor before normalizing.
    weights = np.exp(-omega * t) * -np.expm1(-2 * (omega * (1 - t)))
    return (weights / weights.mean()).astype(np.float32)


def guided_action(agent, observation, noise, previous, schedule, strength, cost):
    """Integrate one action using the caller's Gaussian noise and previous action.

    Each step adds strength * schedule[i] * grad_a J(a) to the BC velocity,
    where J(a) = mean_Q(s, a) - cost / 2 * ||a - previous||^2.
    Evaluate this gradient at the projected action to keep critic inputs in
    range. Leave the evolving latent unclipped until the final Euler step.
    """
    weights = jnp.asarray(schedule, dtype=noise.dtype)
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError("schedule must be a nonempty vector")
    steps = weights.size
    flow = agent.network.select("actor_bc_flow")
    critic = agent.network.select("critic")

    def objective(action):
        q = jnp.mean(critic(observation, actions=action))
        return q - 0.5 * cost * jnp.sum(jnp.square(action - previous))

    def euler(i, latent):
        time = jnp.full((1,), i / steps, dtype=noise.dtype)
        velocity = flow(observation, latent, time)
        guidance = jax.grad(objective)(jnp.clip(latent, -1.0, 1.0))
        return latent + (velocity + strength * weights[i] * guidance) / steps

    return jnp.clip(jax.lax.fori_loop(0, steps, euler, noise), -1.0, 1.0)
