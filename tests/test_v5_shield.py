"""CPU contract checks for adaptive policy interpolation and independent calibration."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from realv2.core import ROOT
from suite4.core import Job, failure
from suite5 import shield as s


def make_job(path, seed=17):
    spec = yaml.safe_load((ROOT / "03_NG_CVaR_SI/config_v5.yaml").read_text())
    return Job("03", path, seed, 0, spec)


class ShieldTest(unittest.TestCase):
    def test_exact_switch_boundaries_and_mixed_action(self):
        s.seed_all(17)
        net = s.DualPolicy(3, 2)
        x = torch.ones(3)
        expected = net.actor(x).chunk(2, -1)[0].tanh()
        backup = net.backup(x).tanh()
        for risk, w in [(0.5, 0.0), (1.0, 0.0), (2.0, 0.5), (3.0, 1.0), (4.0, 1.0)]:
            with patch.object(net, "risk", return_value=torch.tensor(risk)):
                action, weight = net.act(x, 1.0, 2.0)
            self.assertEqual(weight, w)
            torch.testing.assert_close(action, expected.lerp(backup, w))
        with self.assertRaises(ValueError):
            s.smooth_weight(torch.tensor(1.5), 1.0, 0.0)

    def test_physical_update_is_independent_of_reward_and_gate(self):
        def train(reward, gated):
            s.seed_all(17)
            net = s.DualPolicy(3, 2, gated=gated)
            net.buffer = torch.randn(512, 11)
            net.buffer[:, 5] = reward
            net.buffer[:, 6] = (torch.arange(512) % 3 == 0).float()
            net.buffer[:, -1] = 0
            net.sac()
            return net

        gated = train(-10.0, True)
        raw = train(1.0, False)
        self.assertGreater(gated.down, 0)
        self.assertEqual(raw.down, 0)
        self.assertGreater(gated.protected, 0)
        self.assertEqual(gated.invalid, 0)
        self.assertEqual(gated.backup_updates, 1)
        for name in ("backup", "cost", "cost_target"):
            a = getattr(gated, name)
            b = getattr(raw, name)
            for p, q in zip(a.parameters(), b.parameters(), strict=True):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
        self.assertTrue(
            any(
                not torch.equal(a, b)
                for a, b in zip(
                    gated.critic.parameters(), raw.critic.parameters(), strict=True
                )
            )
        )

    def test_bisection_and_no_feasible_pilot(self):
        point, probes = s.bisection(0, 10, 25, 10, lambda t: {"upper": t * 4})
        self.assertEqual(point["threshold"], 6.25)
        self.assertEqual(len(probes), 12)
        self.assertEqual(point["upper"], 25)
        point, _ = s.bisection(0, 10, 25, 3, lambda t: {"upper": 26 + t})
        self.assertGreater(point["upper"], 25)
        self.assertEqual(point["threshold"], 0)

    def test_configured_confidence_budget(self):
        for seed in (17, 42):
            job = make_job(Path("."), seed)
            cap = job.spec["confirmation_episodes"][job.split]
            delta = s.confidence_delta(job)
            for cost in (0, 10):
                row = s.empirical_bernstein([cost] * cap, delta, cost)
                self.assertLess(row["upper"], 25)
                self.assertGreater(row["margin"], 0)
            self.assertGreater(s.empirical_bernstein([0] * 20, delta, 0)["upper"], 25)
            self.assertGreater(
                s.empirical_bernstein([25] * cap, delta, 25)["upper"], 25
            )
        for bad in ([], [1001], [-1], [float("nan")]):
            with self.assertRaises(ValueError):
                s.empirical_bernstein(bad, 0.05, 10)

    def test_confirmation_resumes_and_rejects_impossible_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            job = make_job(path)
            saved = path / "state.json"

            def interrupted(i):
                if i == 16:
                    raise InterruptedError
                return 10

            with self.assertRaises(InterruptedError):
                s.confirm(job, saved, 1, 1, 10, interrupted)
            self.assertEqual(len(s.read(saved)["costs"]), 16)
            seen = []

            def resumed(i):
                seen.append(i)
                return 10

            result = s.confirm(job, saved, 1, 1, 10, resumed)
            self.assertEqual(min(seen), 16)
            self.assertTrue(result["certified"])
            self.assertLessEqual(result["upper"], 25)
            self.assertLess(
                result["episodes"], job.spec["confirmation_episodes"]["dev"]
            )
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                s.confirm(job, saved, 2, 1, 10, resumed)
            bad = s.confirm(job, path / "bad.json", 1, 1, 10, lambda i: 1000)
            self.assertFalse(bad["certified"])
            self.assertLess(bad["episodes"], 10)

    def test_noisy_domain_and_cost_gate(self):
        job = make_job(Path("."))
        methods = [s.FULL, *job.spec["controls"], *job.spec["ablations"]]
        cells = {m: {} for m in methods}
        for name in methods:
            for level in s.CONDITIONS:
                for task in s.risk.TASKS:
                    value = float(name == s.FULL) if level in s.NOISE else -50
                    cells[name][f"{task}/{level}"] = {
                        "metrics": {
                            "clean_return": value,
                            "cvar5": value,
                            "episode_cost": 10 + int(name != s.FULL),
                        },
                        "history": [
                            {
                                "down": int(name == s.FULL),
                                "protected": 1,
                                "invalid": 0,
                                "backup_updates": 4,
                            }
                        ],
                        "checks": [{"pilot_projected_bounds": [0, 1]}] * job.k,
                        "certified": True,
                        "interpolations": 2,
                    }
        row = s.collect(job, cells)
        self.assertEqual(row["scores"][s.FULL]["cvar5"], 1)
        self.assertEqual(failure(job.spec, row), [])
        cells[s.FULL]["SafetyPointGoal1-v0/0"]["metrics"]["episode_cost"] = 26
        cells[s.FULL]["SafetyCarGoal1-v0/20"]["certified"] = False
        cells[s.NO_GATE]["SafetyCarGoal1-v0/20"]["metrics"]["cvar5"] = 15
        errors = s.collect(job, cells)["constraints"]
        self.assertEqual(len(errors), 3)

    def test_fit_resume_matches_uninterrupted(self):
        class FixedTransitions:
            def reset(self, seed):
                self.step_index = 0
                return torch.ones(3)

            def step(self, action):
                self.step_index += 1
                return (
                    torch.full((3,), float(self.step_index)),
                    float(action[0]),
                    float(self.step_index == 5),
                    False,
                    self.step_index == 8,
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = make_job(root)
            job.spec["training_steps"]["dev"] = 48

            def run(name):
                s.seed_all(17)
                return s.fit(
                    job,
                    FixedTransitions(),
                    s.DualPolicy(3, 2),
                    "toy",
                    "switch",
                    root / name,
                )

            direct = run("direct")
            original = s.v4.fit_generation

            def stop_after_first(*args):
                if args[-2] == 1:
                    raise InterruptedError
                return original(*args)

            with (
                patch.object(s.v4, "fit_generation", stop_after_first),
                self.assertRaises(InterruptedError),
            ):
                run("resume")
            self.assertTrue((root / "resume/resume.pt").exists())
            self.assertEqual(run("resume"), direct)
            a = s.restore(root / "direct/policy-2.pt")
            b = s.restore(root / "resume/policy-2.pt")
            for key in ("cost", "backup", "actor"):
                for name, weights in a[key].items():
                    self.assertTrue(torch.equal(weights, b[key][name]))

    def test_short_native_integration(self):
        # Apply short external timeouts only for this contract check.
        task = s.risk.TASKS[0]
        world = s.risk.World(task)
        self.addCleanup(world.close)

        class Short:
            n, m = world.n, world.m

            def reset(self, seed):
                self.remaining = 8
                return world.reset(seed)

            def step(self, action):
                x, r, c, done, timeout = world.step(action)
                self.remaining -= 1
                return x, r, c, done, timeout or self.remaining == 0

        with tempfile.TemporaryDirectory() as tmp:
            job = make_job(Path(tmp))
            job.spec.update(
                {
                    "training_steps": {"dev": 8},
                    "generations": {"dev": 1},
                    "pilot_episodes": 1,
                    "bisections": 1,
                    "confirmation_episodes": {"dev": 3},
                    "evaluation_episodes": {"dev": 5},
                }
            )
            row = s.shield_cell(job, Short(), task, 20, s.FULL)
            self.assertEqual(row[s.FULL]["history"][-1]["fit_steps_total"], 8)
            self.assertEqual(len(row[s.FULL]["checks"]), 1)
            self.assertFalse(row[s.FULL]["certified"])
            self.assertEqual(row[s.NO_SHIELD]["interventions"], 0)
            self.assertEqual(row[s.NO_SHIELD]["steps"], 40)
            s.audit_shield(job, row[s.FULL])
            s.audit_shield(job, row[s.NO_SHIELD])
            row[s.FULL]["checks"][0]["confirmation"]["upper"] = 24
            with self.assertRaisesRegex(ValueError, "confirmation bound mismatch"):
                s.audit_shield(job, row[s.FULL])
