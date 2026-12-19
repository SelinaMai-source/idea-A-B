"""CPU-only counterfactual checks with native macro rollouts and small fixtures."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from suite4.core import Job
from suite5 import cate as c
from suite5.core import config, decide, methods


def fixture(i):
    sign = (-1) ** i
    layout = c.cook.LAYOUTS[(i // 2) % 5]
    obs = (
        f"Kitchen {layout}. In 10 frames the pair attempted 8 moves, occupied "
        "1 joint positions, held 1 item configurations and scored 0. Now at ((0,0),(0,1)), holding (None,None)."
    )
    return {
        "state": [[sign, 1]] * c.T,
        "work": 5,
        "future": [int(sign > 0)] * c.T,
        "alternatives": [[[sign, 4, 8], [-sign, 5, 9]]] * c.T,
        "soups": 2,
        "seed": i,
        "start": 1,
        "seat": i % 2,
        "obs": [obs] * c.T,
    }


class CausalStoppingTest(unittest.TestCase):
    def test_paired_sign_ranking_and_no_peeking(self):
        train = [fixture(i) for i in range(48)]
        states = np.array([fixture(i)["state"] for i in range(2)])
        perturbed = states.copy()
        perturbed[:, 1:] *= -1
        _, uplift, cost, _ = c.estimate(
            train, np.concatenate((states, perturbed)), 17, 0
        )
        np.testing.assert_allclose(uplift[:2, 0], uplift[2:, 0], rtol=1e-5)
        self.assertTrue(np.all(uplift[0, :, 0] > 0.5))
        self.assertTrue(np.all(uplift[1, :, 0] < -0.5))
        np.testing.assert_equal(
            (uplift[:2] - cost[:2]).argmax(-1), [[0] * c.T, [1] * c.T]
        )

    def test_event_ablation_independent_of_soup_labels(self):
        train = [fixture(i) for i in range(4)]
        states = np.array([r["state"] for r in train])
        a = c.event_estimate(train, states, 5.0, 17, 0)
        for r in train:
            del r["soups"]
            for pair in r["alternatives"]:
                for arm in pair:
                    arm[0] = 500
        b = c.event_estimate(train, states, 5.0, 17, 0)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_resume_preserves_paired_namespaces(self):
        spec = config("05")
        spec["trials_per_layout"] = {"fit": 2, "calibration": 2, "dev": 2}

        def tiny(kit, policy, seed, seat):
            return {"seed": seed, "seat": seat}

        with (
            TemporaryDirectory() as tmp,
            patch.object(c.sim, "clone_train", return_value=None),
            patch.object(c.cook, "fast_policy", return_value=None),
            patch.object(c, "matched", side_effect=tiny) as score,
        ):
            original = c.collect(Job("05", Path(tmp), 17, 0, spec))
            self.assertEqual(score.call_count, 30)
            resumed = c.collect(Job("05", Path(tmp), 17, 1, spec))
            self.assertEqual(score.call_count, 30)
            self.assertEqual(original, resumed)
            self.assertEqual(len({r["seed"] for part in resumed for r in part}), 30)

    def test_wait_for_better_opportunity(self):
        features = np.ones((8, c.T, 1))
        gain = np.tile([0.2, 0.75, -0.1, -0.25], (8, 1))
        delta, myopic = c.backward(features, gain, gain[:4], 2.0)
        self.assertTrue(np.all(c.sim.times(delta[:, c.sim.CENTRE]) == 1))
        self.assertTrue(np.all(c.sim.times(myopic[:, c.sim.CENTRE]) == 0))
        self.assertTrue(np.all(c.sim.times(delta[:, -1]) == c.T))
        self.assertTrue(np.all(delta <= myopic))

    def test_native_ten_step_recovery_on_blocked_episode(self):
        kit = c.cook.Kitchen(
            c.cook.OvercookedGridworld.from_layout_name("cramped_room")
        )

        # Repeated north moves reach a wall, generating observable blockage.
        def policy(_):
            return np.array([0.0, -200.0, -200.0, -200.0, -200.0, -200.0])

        with patch.object(c, "skill", wraps=c.skill) as calls:
            row = c.matched(kit, policy, 1234, 1)
        self.assertEqual(calls.call_count, c.T * len(c.ARMS) * 10)
        self.assertLess(row["start"], 31)
        self.assertTrue(c.v4.observe([row])[1][0, 0])
        paths = np.array(row["alternatives"])
        self.assertEqual(paths.shape, (c.T, 2, 3))
        self.assertTrue(np.all((paths[:, :, 2] > 0) & (paths[:, :, 2] <= 10)))

    def test_common_dual_and_area(self):
        net = np.array([[0.0, 2.0, 0.0, 0.0, 0.0], [0.0, -2.0, 0.0, 0.0, 0.0]])
        arms = np.zeros((2, c.T), dtype=int)
        decision = np.full((2, len(c.sim.CHARGES), c.T), -1.0)
        decision[0, :, 1] = 1.0
        bounds = c.dual({"rule": decision}, arms, net, 17)
        self.assertEqual(bounds["nodes"], [1, 2, 2, 2])
        self.assertEqual(bounds["exact"], 1.0)
        self.assertGreaterEqual(bounds["upper"], bounds["exact"] - 1e-8)
        paths = np.zeros((1, c.T + 1, 3))
        paths[0, 0] = [2.0, 3.0, 10.0]
        paths[0, c.T] = [0.0, 4.0, 0.0]
        area, _ = c.frontier(paths, np.array([[0, c.T]]))
        self.assertEqual(area, 1.5)

    def test_closed_tiny_panel_and_ablation_gate(self):
        j = Job("05", Path("."), 17, 0, config("05"))
        rng = np.random.default_rng(0)

        def features(root, stream, phase, holder):
            n = 32 if phase == "train" else 10
            x = torch.tensor(rng.normal(size=(n, c.T, 8)), dtype=torch.float32)
            events = np.zeros((n, c.T), dtype=bool)
            events[::2, 1] = True
            return x, events, events.astype(float)

        def online(root, rows, holder):
            return torch.zeros((len(rows), c.T, 8)), np.zeros((len(rows), c.T))

        data = (
            [fixture(i) for i in range(48)],
            [fixture(i) for i in range(48, 68)],
            [fixture(i) for i in range(70, 80)],
        )
        with (
            patch.object(c, "collect", return_value=data),
            patch.object(c.sim, "features", side_effect=features),
            patch.object(c.sim, "embed_online", side_effect=online),
        ):
            row = c.panel(j)
        self.assertEqual(set(row["scores"]), set(methods(j.spec)))
        for stream in ("cook", "meld"):
            self.assertEqual(
                set(row["details"]["logged_timing_only"][stream]), set(row["scores"])
            )
        self.assertEqual(row["scores"][c.NEVER]["autonomy"], 1.0)
        self.assertEqual(row["scores"][c.NEVER]["soup_gain"], 0.0)
        self.assertEqual(row["scores"][c.NEVER]["auc"], 0.0)
        self.assertTrue(all(v["dual_gap"] >= -1e-8 for v in row["scores"].values()))
        row["scores"][c.NO_EFFECT]["soup_gain"] = (
            row["scores"][c.FULL]["soup_gain"] + 1.0
        )
        self.assertIn("No-CATE exceeds full on soup_gain", decide(j.spec, row, False))
