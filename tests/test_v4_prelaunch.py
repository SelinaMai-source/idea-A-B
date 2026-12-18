"""CPU regression tests. Only development observations and training inputs are read."""

import copy
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from realv2.core import digest, read
from realv2.panel.common import restore
from suite3 import stop as sim
from suite3.base import STORE, hashfile
from suite4 import alignment, safety, stopping
from suite4.core import Job, config


def previous(stage):
    folder = STORE / "runs" / stage
    receipt = read(folder / "published.json")
    return folder / receipt["key"]


def development(stage):
    return Job(stage, Path.cwd(), 17, 0, config(stage))


class JudgeTests(unittest.TestCase):
    def test_raw_attribute_counts_and_gate(self):
        root = previous("10")
        raw = root / "armo-validation.json"
        original = hashfile(raw)
        info = read(root / "dev-r0.json")["diagnostics"]
        self.assertEqual(read(raw)["armo_accuracy"], info["armo_accuracy"])
        for name, score in info["armo_accuracy"].items():
            self.assertEqual(score, info["correct"][name] / info["pairs"][name])
        spec = config("10")
        self.assertEqual(spec["armo_min_accuracy"], 0.68)
        self.assertEqual(len(alignment.a.checks(info)), 4)
        self.assertEqual(alignment.judge_checks(info, spec["armo_min_accuracy"]), [])
        self.assertEqual(hashfile(raw), original)

    def test_boundary_and_refusal_protections(self):
        info = read(previous("10") / "dev-r0.json")["diagnostics"]
        info["armo_accuracy"] = dict.fromkeys(alignment.a.judge.ATTRS, 0.68)
        minimum = config("10")["armo_min_accuracy"]
        self.assertFalse(alignment.judge_checks(info, minimum))
        for name in info["armo_accuracy"]:
            for score in [np.nextafter(0.68, 0.0), np.nan, None]:
                row = copy.deepcopy(info)
                if score is None:
                    del row["armo_accuracy"][name]
                else:
                    row["armo_accuracy"][name] = score
                self.assertIn(name + " accuracy", alignment.judge_checks(row, minimum))
        for key, val in [("flip_rate", 0.02), ("balanced_accuracy", 0.7499)]:
            row = copy.deepcopy(info)
            row["refusal_validation"][key] = val
            self.assertTrue(alignment.judge_checks(row, minimum))
        self.assertTrue(alignment.judge_checks(info | {"benign_pairs": 199}, minimum))

    def test_prerequisite_reaches_policy_panel(self):
        info = read(previous("10") / "dev-r0.json")["diagnostics"]
        job = development("10")
        with (
            patch.object(alignment.a, "prereq", return_value=(info, [], None)),
            patch.object(alignment.a, "panels", side_effect=StopIteration) as panels,
        ):
            self.assertRaises(StopIteration, alignment.panel, job)
            panels.assert_called_once_with(job.run, "dev")
            info["armo_accuracy"]["coherence"] = 0.679
            self.assertEqual(alignment.panel(job)["blocked"], ["coherence accuracy"])
            self.assertEqual(panels.call_count, 1)


class BudgetTests(unittest.TestCase):
    """Check accounting and CPU training interfaces without scoring a policy."""

    class Counter:
        def __init__(self, horizon):
            self.horizon = horizon
            self.total = 0

        def reset(self, seed):
            self.left = self.horizon

        def step(self, action):
            self.left -= 1
            self.total += 1
            return None, None, None, False, self.left == 0

    class Recorder:
        count = 0

        def train_episode(self, env, level, seed):
            env.reset(seed)
            while True:
                self.count += 1
                if env.step(None)[-1]:
                    return

    def test_step_targets_ignore_rejected_proposals(self):
        spec = config("03")
        for seed, expected in [
            (17, [34000, 67000, 100000]),
            (42, [30000, 60000, 90000, 120000, 150000]),
        ]:
            job = Job("03", Path.cwd(), seed, 0, spec)
            self.assertEqual(job.k, len(expected))
            env = self.Counter(1000)
            spent = 0
            for k, target in enumerate(expected):
                # Each proposal here starts at an untrained snapshot.
                spent, n = safety.fit_generation(
                    job, env, self.Recorder(), "test", "switch", k, spent
                )
                self.assertGreater(n, 0)
                self.assertEqual(spent, target)
                self.assertEqual(env.total, spent)

    def test_native_last_training_window(self):
        # Exercise the final partial rollout. No full training job or evaluation.
        job = development("03")
        task = "SafetyPointButton1-v0"
        env = safety.old.World(task)
        self.addCleanup(env.close)
        target = job.spec["training_steps"]["dev"]
        for mode in ("PPO-Lagrangian", "WCSAC", job.spec["full"]):
            with self.subTest(mode=mode), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(17)
                net = safety.Controller(env.n, env.m, mode)
                spent, count = safety.fit_generation(
                    job, env, net, task, 0, job.k - 1, target - 32
                )
                self.assertEqual((spent, count, net.count), (target, 1, 32))
                self.assertTrue(net.opts[0].state)
                self.assertTrue(all(p.isfinite().all() for p in net.actor.parameters()))

    def test_short_episodes_and_resumption(self):
        job = development("03")
        env = self.Counter(711)
        spent = 34000
        for k in (1, 2):
            spent, _ = safety.fit_generation(
                job, env, self.Recorder(), "test", 30, k, spent
            )
        self.assertEqual(env.total, 66000)
        self.assertEqual(spent, 100000)


def cached_margins(root, rows):
    """Rebuild the small stopping head from frozen CPU embeddings only."""

    def missing(*args, **kwargs):
        raise AssertionError("This check needs the existing read-only embedding cache")

    with (
        patch.object(sim.old, "vl", missing),
        patch.object(sim.old, "save", missing),
        patch.object(sim, "save", missing),
    ):
        online, _ = sim.embed_online(root, rows, [])
        train, events, _ = sim.old.features(
            SimpleNamespace(base=root, key="enc"), "cook", "train", []
        )
    mu = train.mean((0, 1))
    sd = train.std((0, 1)).clamp_min(1e-5)
    x, z = (train - mu) / sd, (online - mu) / sd
    encoder, _ = sim.fit_belief(x, events, 17, sim.FULL, 0)
    return sim.margins(encoder(x), encoder(z), events, sim.FULL, 0)


class RecoveryTests(unittest.TestCase):
    def test_prefix_and_nonblocked_windows(self):
        m = np.full((2, sim.T), -0.2)
        mask = np.zeros(m.shape, dtype=bool)
        mask[0, 1] = True
        names = np.array(["kitchen", "kitchen"])
        observed = stopping.closed_times(m, names, mask, {"kitchen": 0.3})
        np.testing.assert_array_equal(observed, [1, sim.T])
        m[0, 2:] = 1
        mask[0, 2:] = True
        np.testing.assert_array_equal(
            stopping.closed_times(m, names, mask, {"kitchen": 0.3}), observed
        )
        self.assertEqual(stopping.calibrate(m, names, ~np.ones_like(mask), 0.5), {})

    def replay(self, root, layout, rep, row, t):
        # Same official 400-step simulator, two seats and matched uniform draws.
        cook = sim.cook
        mdp = cook.OvercookedGridworld.from_layout_name(layout)
        kit = cook.Kitchen(mdp)
        model = cook.net(cook.encode(mdp, mdp.get_standard_start_state()).shape[1])
        model.load_state_dict(restore(root / "bc" / f"{layout}-17.pt"))
        policy = cook.fast_policy(model)
        seed = int(digest(f"{layout}/17/{rep}/dev")[:8], 16)
        uniforms = np.random.default_rng(seed).random((400, 2))
        seat = rep % 2
        original = cook.OvercookedEnv.step
        actions = []

        def record(env, joint, *args, **kwargs):
            self.assertIn(joint[seat], cook.Action.ALL_ACTIONS)
            actions.append(joint[seat])
            return original(env, joint, *args, **kwargs)

        with patch.object(cook.OvercookedEnv, "step", record):
            base = sim.play(layout, kit, policy, uniforms, seat)
            when = 10 * (base["start"] + t + 1)
            alt = sim.play(layout, kit, policy, uniforms, seat, when)
        self.assertEqual(len(actions), 800)
        self.assertEqual(row["obs"], base["obs"])
        self.assertEqual(alt["obs"][: t + 1], base["obs"][: t + 1])
        self.assertEqual(actions[:when], actions[400 : 400 + when])
        self.assertEqual(int(actions[when] != actions[400 + when]), alt["changed"])
        self.assertEqual(
            [alt["soups"] - base["soups"], alt["work"], alt["changed"]],
            row["actions"][t],
        )
        return alt["changed"]

    def test_native_deadlock_substitution(self):
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")
        self.assertFalse(torch.cuda.is_available())
        root = previous("05")
        ids = [(name, i) for name in sim.cook.LAYOUTS for i in range(4)]
        rows = [read(root / "dev/17" / name / f"{rep}.json") for name, rep in ids]
        delta = cached_margins(root, rows)
        job = development("05")
        # Cross-fit the two sides of the old development panel. No test games.
        for side in (0, 1):
            fit = [i for i, (_, rep) in enumerate(ids) if rep // 2 == side]
            held = [i for i in range(len(ids)) if i not in fit]
            history, bias = stopping.calibrate_policy(
                job, delta[fit], [rows[i] for i in fit], False
            )
            layouts, blocked = stopping.observe([rows[i] for i in held])
            margin = stopping.shifted(delta[held], history[-1]["offset"])[:, sim.CENTRE]
            unadjusted = stopping.closed_times(margin, layouts, blocked, {})
            before = int((unadjusted < sim.T).sum())
            choices = stopping.closed_times(margin, layouts, blocked, bias)
            paths = np.array([rows[i]["actions"] for i in held])
            effects = stopping.impacts(choices, paths, blocked)
            self.assertGreater(effects["triggered"], before)
            self.assertGreater(effects["deadlock_substitutions"], 0)
            self.assertLessEqual(effects["substitutions"], effects["triggered"])
            live = 0
            for i, t in zip(held, choices, strict=True):
                if t < sim.T:
                    live += self.replay(root, *ids[i], rows[i], int(t))
            self.assertEqual(live, effects["substitutions"])
            print(
                "native recovery fold",
                side,
                "without bias",
                before,
                effects,
                flush=True,
            )
