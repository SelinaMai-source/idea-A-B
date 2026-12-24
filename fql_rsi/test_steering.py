"""CPU checks for the two guidance schedules and their common integrator."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

if __package__:
    from .steering import guided_action, schedule
else:
    from steering import guided_action, schedule


class LinearNetwork:
    """Analytic BC velocity t and ensemble mean Q gradient 2 * observation."""

    def select(self, name):
        return getattr(self, name)

    def actor_bc_flow(self, observation, action, time):
        return jnp.ones_like(action) * time

    def critic(self, observation, actions):
        q = jnp.dot(observation, actions)
        return jnp.stack([q, 3 * q])


class TestSteering(unittest.TestCase):
    network = LinearNetwork()

    def test_schedule(self):
        np.testing.assert_array_equal(schedule(10, 0), np.ones(10))
        raw = np.sinh(3 * (1 - np.arange(10) / 10))
        np.testing.assert_allclose(schedule(10, 3), raw / raw.mean(), rtol=1e-6)
        for omega in (1e-12, 3, 1000):
            weights = schedule(10, omega)
            self.assertTrue(np.all(np.diff(weights) <= 0))
            self.assertAlmostEqual(float(weights.mean()), 1.0, places=6)
        for args in ((0, 1), (5, -1), (2, np.nan)):
            with self.assertRaises(ValueError):
                schedule(*args)

    def test_guided_euler(self):
        obs = jnp.array([0.4, -0.3])
        noise = jnp.array([0.1, -0.1])
        previous = jnp.array([-0.5, 0.2])

        @jax.jit
        def action(weights, strength, cost):
            return guided_action(self, obs, noise, previous, weights, strength, cost)

        for omega in (0, 3):
            weights = schedule(4, omega)
            expected = np.array(noise)
            for i, weight in enumerate(weights):
                grad = 2 * np.array(obs) - 0.5 * (expected - np.array(previous))
                expected += (i / 4 + 0.2 * weight * grad) / 4
            np.testing.assert_allclose(action(weights, 0.2, 0.5), expected, atol=1e-6)
            np.testing.assert_allclose(action(weights, 0.0, 0.5), noise + 0.375, atol=1e-6)
            np.testing.assert_array_equal(action(weights, 10.0, 0.0), [1, -1])


if __name__ == "__main__":
    unittest.main()
