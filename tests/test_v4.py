"""CPU contract checks only. No benchmark rollout, checkpoint or evaluation data required."""

import copy
import fcntl
import importlib
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from suite4 import (
    alignment,
    meta,
    publish,
    safety,
    stopping,
    worlds,
)
from suite4 import core as c
from suite4 import handoff as h


def receipt(stage):
    spec = c.config(stage)
    row = c.result(
        {
            name: dict.fromkeys(spec["metrics"], 0.0)
            for name in [spec["full"], *spec["controls"], *spec["ablations"]]
        },
        dict.fromkeys(spec["mechanisms"], True),
        {},
    )
    row.update(seed=17, revision=0, reason=spec["revisions"][0], failed=[])
    return spec, row


class ControlTests(unittest.TestCase):
    def test_tail_estimator(self):
        x = safety.summarize([[i, 0, i + 10] for i in range(40)])
        self.assertEqual(x["upper_cost"], 48.5)
        self.assertEqual(x["cvar5"], 0.5)
        self.assertEqual(x["peak_cost"], 47.0)
        self.assertEqual(x["worst_window"], 2.0)

    def test_certificate(self):
        a = {"episode_cost": 20, "upper_cost": 25, "peak_cost": 23, "worst_window": -2}
        self.assertTrue(safety.certificate(a, a, 1, "full"))
        self.assertFalse(safety.certificate(a | {"upper_cost": 26}, None, 2, "full"))
        self.assertFalse(safety.certificate(a | {"worst_window": -4}, a, 1, "full"))
        self.assertTrue(
            safety.certificate(a | {"worst_window": -4}, a, 1, "No-Regression-Gate")
        )
        self.assertFalse(
            safety.certificate(a | {"upper_cost": 26}, a, 1, "No-Regression-Gate")
        )

    def test_noise_asymmetry(self):
        w = safety.feedback(
            torch.zeros(3, 3, 40),
            torch.tensor([-1.0, 1.0, -1.0]),
            torch.tensor([0.0, 0.0, 1.0]),
            0.16,
        )
        torch.testing.assert_close(w, torch.tensor([0.16, 1.0, 1.0]))

    def test_outer_state(self):
        original = safety.Phi()
        updated = original.update(
            {"clean_return": 2, "cvar5": -8, "upper_cost": 40}, 0.4
        )
        self.assertLess(updated.upper, original.upper)
        self.assertLess(updated.lower, original.lower)
        self.assertGreater(updated.width, original.width)
        self.assertTrue(all(a > b for a, b in zip(updated.gains, original.gains)))

    def test_gradient_shapes(self):
        torch.set_num_threads(1)
        for mode in (safety.FULL, "SAC-Lagrangian", "WCSAC"):
            net = safety.Controller(3, 2, mode)
            net.buffer = torch.zeros(2, 11)
            alt = copy.deepcopy(net)
            alt.sac()
            self.assertTrue(all(p.isfinite().all() for p in alt.actor.parameters()))
            self.assertFalse(net.opts[0].state)
            self.assertTrue(alt.opts[0].state)

    def test_impact_decay_and_omission(self):
        x = np.zeros((2, stopping.sim.T + 1, 3))
        x[:, stopping.sim.T, 1] = 5
        x[0, 0] = [1, 2, 1]
        effect = stopping.impacts(np.array([0, stopping.sim.T]), x)
        self.assertAlmostEqual(effect["persistent"], 0.3)
        self.assertAlmostEqual(effect["temporary"], 0.5)
        offset, state = stopping.adjust(0, 0, effect, 0, False)
        self.assertGreater(offset, stopping.adjust(0, 0, effect, 0, True)[0])
        self.assertAlmostEqual(
            stopping.adjust(0, state, dict(effect, persistent=0), 0, False)[1], 0.24
        )

    def test_stable_feedback(self):
        prior = np.arange(4.0)
        w, d, l = alignment.influence(prior, prior, 2)
        np.testing.assert_allclose(w, 1.0)
        w, d, l = alignment.influence(prior, [9, 1, 2, 3], 2)
        self.assertEqual(d[0], 1)
        self.assertGreater(l[0], 0.9)
        self.assertLess(w[0], min(w[1:]))

    def test_multiple_comparisons(self):
        self.assertEqual(meta.corrected([0] * 50, 6), 1)
        self.assertAlmostEqual(meta.corrected([1] * 8, 6), 6 / 256)
        self.assertEqual(meta.corrected([-1] * 4, 3), 1)

    def test_purge(self):
        paths = [Path(f"/group/{i}/trace") for i in range(4)]
        self.assertEqual(meta.purge(paths, {("2", "group")}, 2), [paths[-1]])

    def test_cluster_alignment(self):
        with self.assertRaises(ValueError):
            worlds.paired_rows([], [], {}, [9, 9], {}, [])
        spec, row = receipt("08")
        for k in spec["metrics"]:
            row["units"][k] = {"ids": [2, 2, 4]} | {
                m: [0.0, 0.0, 0.0] for m in row["scores"]
            }
        rows = [copy.deepcopy(row) for i in range(3)]
        contrast = c.infer(spec, rows)["sr5"]["contrasts"]["ReAct"]
        self.assertEqual(contrast["draws"], 10000)
        self.assertEqual(contrast["clusters"], 2)
        self.assertEqual(contrast["holm_p"], 1)
        rows[0]["units"]["sr5"]["ids"].reverse()
        self.assertRaises(ValueError, c.infer, spec, rows)


class QueueTests(unittest.TestCase):
    def test_order_and_panels(self):
        self.assertEqual(
            list(c.DIRS), ["03", "05", "10", "11", "12", "13", "14", "15", "08"]
        )
        script = (c.ROOT / "run_v4.sh").read_text()
        self.assertIn("for stage in " + " ".join(c.DIRS) + " summary", script)
        for k, d in c.DIRS.items():
            spec, row = receipt(k)
            self.assertTrue(
                callable(importlib.import_module("suite4." + spec["module"]).panel)
            )
            self.assertEqual(
                spec["seeds"],
                [42, 123, 2026]
                if k in ("08", "10", "11", "12", "15")
                else [42, 123, 2026, 777, 999],
            )
            self.assertEqual(len(spec["revisions"]), 3)
            self.assertEqual(c.failure(spec, row), [])
            self.assertTrue(set(spec["gate_metrics"]) <= spec["metrics"].keys())
            self.assertIn(spec["primary"], spec["gate_metrics"])
            self.assertEqual(c.key_for(k), c.key_for(k))
            if int(k) >= 11:
                self.assertEqual(
                    set(importlib.import_module(d + ".baseline").methods()),
                    set(row["scores"]),
                )
                importlib.import_module(d + ".run_exp")

    def test_archived_and_unmanaged_blocked(self):
        with patch.object(h, "branch"), patch.dict(os.environ, {"RSI_ENGINE": "0"}):
            self.assertRaises(ValueError, h.require, "04")
            self.assertRaises(ValueError, h.require, "06")
            self.assertRaises(RuntimeError, h.require, "03")

    def test_cpu(self):
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")
        self.assertFalse(torch.cuda.is_available())

    def test_exclusive_and_incomplete(self):
        with TemporaryDirectory() as path, patch.object(h, "PRIOR", Path(path)):
            (Path(path) / "logs").mkdir()
            f = Path(path) / "logs/queue.status"
            f.write_text("stage=finished exit=0")
            with (Path(path) / "queue.lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with patch.object(h, "git", side_effect=AssertionError):
                    self.assertFalse(h.released())
            f.write_text("stage=finished exit=1")
            self.assertFalse(h.released())
            f.write_text("stage=finished exit=0")
            with patch.object(h, "git", return_value="12.12_v3"):
                self.assertFalse(h.released())

    def test_no_ablation_reversal(self):
        for k in c.DIRS:
            spec, row = receipt(k)
            row["active"][spec["mechanisms"][0]] = False
            self.assertTrue(c.failure(spec, row))
            row["active"][spec["mechanisms"][0]] = True
            for metric in spec["gate_metrics"]:
                for m in spec["ablations"]:
                    row["scores"][m][metric] = spec["metrics"][metric]
                    self.assertTrue(c.failure(spec, row))
                    row["scores"][m][metric] = 0

    def test_locked_split(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            spec, row = receipt("03")
            job = c.Job("03", base, 42, 0, spec)
            self.assertRaises(FileNotFoundError, c.authorize, job)
            self.assertRaises(
                ValueError, c.freeze, base, spec, dict(row, failed=["budget"])
            )
            path = base / "dev-0.json"
            c.write(path, row)
            c.freeze(base, spec, row)
            c.authorize(job)
            for seed, rev in [(17, 0), (42, 1), (18, 0)]:
                self.assertRaises(
                    ValueError, c.authorize, c.Job("03", base, seed, rev, spec)
                )
            c.write(path, dict(row, details={"edited": True}))
            self.assertRaises(RuntimeError, c.authorize, job)

    def test_render_audit(self):
        with TemporaryDirectory() as tmp:
            spec, row = receipt("05")
            d = {
                "spec": spec,
                "dev": [row],
                "test": [],
                "failed": ["check"],
                "test_locked": True,
                "statistics": c.infer(spec, [row]),
            }
            folder = Path(tmp)
            publish.reports(d, folder)
            (folder / "REPORT.md").write_text("inconsistent")
            self.assertRaises(ValueError, publish.verify, folder)

    def test_blocked_prerequisite(self):
        spec, row = receipt("10")
        row.update(
            scores={},
            active={},
            blocked=["judge"],
            failed=["judge"],
            details={"armo_accuracy": {"a": 0.6}},
        )
        self.assertEqual(c.failure(spec, row), ["judge"])
        with TemporaryDirectory() as tmp:
            publish.reports(
                {
                    "spec": spec,
                    "dev": [row],
                    "test": [],
                    "failed": ["judge"],
                    "test_locked": True,
                    "statistics": c.infer(spec, [row]),
                },
                Path(tmp),
            )


class RestartTests(unittest.TestCase):
    def test_retries_and_split_freeze(self):
        from suite4 import stopping

        calls = []

        def unit(j):
            calls.append((j.seed, j.rev))
            _spec, row = receipt(j.stage)
            if j.rev == 0:
                row["constraints"] = ["inactive"]
            if j.seed == 123 and calls.count((123, 1)) == 1:
                raise InterruptedError
            return row

        with (
            TemporaryDirectory() as f,
            patch.object(c, "BASE", Path(f)),
            patch.object(h, "require"),
            patch.object(stopping, "panel", unit),
        ):
            self.assertRaises(InterruptedError, c.run_stage, "05")
            out = c.run_stage("05")
            self.assertFalse(out["test_locked"])
            self.assertEqual(
                calls,
                [
                    (17, 0),
                    (17, 1),
                    (42, 1),
                    (123, 1),
                    (123, 1),
                    (2026, 1),
                    (777, 1),
                    (999, 1),
                ],
            )
            self.assertEqual(c.run_stage("05"), out)
            publish.reports(out, Path(f))
            self.assertEqual(publish.verify(Path(f)), out)

    def test_revision_limit(self):
        calls = []

        def fail(j):
            calls.append(j.rev)
            _, row = receipt("03")
            row["constraints"] = ["failure"]
            return row

        with (
            TemporaryDirectory() as f,
            patch.object(c, "BASE", Path(f)),
            patch.object(h, "require"),
            patch.object(safety, "panel", fail),
        ):
            out = c.run_stage("03")
            self.assertTrue(out["test_locked"])
            self.assertEqual(calls, [0, 1, 2])
            self.assertFalse(list(Path(f).rglob("freeze.json")))

    def test_reserved_task_families(self):
        paths = [
            Path("/train") / k / "id" / "game"
            for k in (
                "pick_heat_then_place_in_recep-X",
                "other-Y",
                "look_at_obj_in_light-X",
            )
        ]
        with patch.object(worlds.actor.old, "games", return_value=paths):
            self.assertEqual(worlds.evolution("train"), paths[1:2])
            self.assertRaises(ValueError, worlds.evolution, "valid_unseen")
        values = {"a": [{"s": 1}, {"s": 0}, {"s": 1}]}
        self.assertEqual(worlds.transfer_report(paths, values, "s")["means"]["a"], 1.0)


class InterfaceTests(unittest.TestCase):
    def test_registered_training_layout_shapes(self):
        from suite4 import curriculum

        env = curriculum.env
        model = curriculum.network()
        for name in env.TRAIN:
            if name.startswith("MiniGrid"):
                grid = env.gym.make(name)
                try:
                    obs, _ = grid.reset(seed=17)
                    self.assertEqual(obs["image"].size + 6, model[1][0].in_features)
                    self.assertIn(env.expert(grid.unwrapped), [0, 1, 2])
                finally:
                    grid.close()
            else:
                mdp = env.cook.OvercookedGridworld.from_layout_name(name)
                kit = env.cook.Kitchen(mdp)
                state = mdp.get_standard_start_state()
                self.assertEqual(
                    len(kit.describe(state, 0)[0]), model[0][0].in_features
                )
                self.assertEqual(
                    len(env.cook.human_input(kit, state, 1)),
                    env.cook.encode(mdp, state).shape[1],
                )

    def test_training_actuator_reset(self):
        from suite4.regime import env

        world = env.Dynamics()
        try:
            x = world.reset(17)
            world.gain = 0.55
            y = world.reset(17)
            self.assertEqual(tuple(x.shape), tuple(y.shape))
            self.assertEqual(len(x), world.n)
            self.assertTrue(x.isfinite().all() and y.isfinite().all())
        finally:
            world.close()
