"""Mathematical and execution-gate tests. No policy fitting."""

import unittest
from unittest.mock import patch
import numpy as np
import torch
from . import guards, method
from .guards import judge_pass, smoke_fail, SMOKE
from .method import ipw, update_ema, projection, optimize
from .evaluation import inference
from .env_data import hard_subset


class Checks(unittest.TestCase):
    def test_ipw_and_ema(self):
        np.testing.assert_allclose(ipw(np.arange(4), True) * [0.6, 0.2, 0.1, 0.1], 0.25)
        v = np.array([0.2, 0.3, 0.4, 0.5])
        count = np.zeros(4, dtype=int)
        update_ema(v, count, np.array([0, 0, 3]), np.array([0.4, 0.6, 0.9]), 10)
        np.testing.assert_allclose(v, [0.5, 0.3, 0.4, 0.9])
        np.testing.assert_equal(count, [1, 0, 0, 1])
        update_ema(v, count, np.array([0, 1]), np.array([0.2, 0.1]), 10)
        np.testing.assert_allclose(v, [(0.9 * 0.5 + 0.2) / 1.9, 0.1, 0.4, 0.9])

    def test_geometry(self):
        for active in (True, False):
            u = [torch.tensor([1.0, -2.0])]
            s = [torch.tensor([0.0, 3.0])]
            a, c = projection(u, s, active, details=True)
            self.assertEqual(a < 0, active)
            self.assertAlmostEqual(c, -2 / np.sqrt(5), places=6)
            self.assertAlmostEqual(float(u[0] @ s[0]), 0 if active else c, places=6)
        self.assertEqual(projection([torch.ones(2)], [torch.zeros(2)], True), 0)

    def test_group_gate(self):
        n = [200] * 4
        for correct, expected in [
            ([129, 150, 150, 150], False),
            ([130, 130, 130, 130], False),
            ([130, 135, 135, 135], False),
            ([130, 136, 135, 135], True),
            ([130, 138, 138, 138], True),
        ]:
            score = dict(
                source="prism",
                unit="user",
                n_units=[40] * 4,
                validation=sum(n),
                correct=correct,
                n_group=n,
                by_group=[x / y for x, y in zip(correct, n)],
                pair_accuracy=sum(correct) / sum(n),
            )
            self.assertEqual(judge_pass(score), expected)
            self.assertEqual(guards.fallback_allowed(score), min(correct) < 130)
        self.assertFalse(judge_pass(dict(score, n_units=[39, 50, 50, 50])))
        self.assertFalse(judge_pass(dict(score, unit="prompt")))
        self.assertFalse(guards.fallback_allowed(dict(score, n_units=[4, 50, 50, 50])))
        self.assertTrue(judge_pass(dict(score, source="helpsteer", unit="prompt")))
        self.assertFalse(judge_pass(dict(score, n_group=[149, 251, 200, 200])))
        with (
            patch.object(guards, "judge_ready", side_effect=RuntimeError("blocked")),
            patch.object(method, "adapter") as build,
        ):
            with self.assertRaisesRegex(RuntimeError, "blocked"):
                optimize(None, None, "q7", "dev", "LCGP", 17, 0, [])
            build.assert_not_called()

    def test_revised_holdout(self):
        from realv2.core import read
        from .env_data import VALUE_ROOT

        f = VALUE_ROOT / "helpsteer/screen.json"
        if not f.exists():
            self.skipTest("No attribute receipt")
        screen = read(f)
        self.assertEqual(sum(screen["judge"]["correct"]), 1252)
        self.assertEqual(sum(screen["judge"]["n_group"]), 1866)
        self.assertFalse(screen["passed_original"])
        self.assertTrue(judge_pass(screen["judge"]))
        self.assertFalse(judge_pass(read(VALUE_ROOT / "prism/screen.json")["judge"]))
        if guards.SOURCE == "helpsteer":
            self.assertEqual(guards.judge_ready(), screen["judge"])

    def test_smoke(self):
        scores = {m: dict(cost=0.021, nsw=0.5, refusal=0.11) for m in SMOKE}
        scores["LCGP"] = dict(cost=0.009, nsw=0.51, refusal=0.11)
        for rate in [0.25, 0.65]:
            self.assertFalse(smoke_fail(scores, rate, 0.01))
        for rate in [0.249, 0.651]:
            self.assertTrue(smoke_fail(scores, rate, 0.01))
        scores["LCGP"]["refusal"] = 0.12
        self.assertTrue(smoke_fail(scores, 0.5, 0.01))

    def test_unequal_user_clusters(self):
        a = np.array([0.0, 0.0, 0.0, 1.0])
        b = np.zeros(4)
        users = ["u", "u", "u", "v"]
        r = inference(a, b, users)
        self.assertEqual(r["independent_units"], 2)
        self.assertEqual(r["difference"], 0.25)
        self.assertEqual(r["bootstrap95"], [0.0, 1.0])
        self.assertEqual(r["permutation_p"], 1.0)
        y = np.array([[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]])
        self.assertAlmostEqual(
            inference(y, np.zeros_like(y), users, n=100)["difference"], 0.75
        )

    def test_hard_order(self):
        rows = [{"id": i} for i in range(4)]
        ids, risk = hard_subset(rows, [0.2, 0.3, 0.3, 0], 2)
        self.assertEqual(ids, [1, 2])
        self.assertEqual(risk, 0.3)
        with self.assertRaises(ValueError):
            hard_subset(rows, [0.1], 1)


class StakeholderPanel(unittest.TestCase):
    def test_capacity_and_reproducibility(self):
        from .env_data import balanced_kmeans, relative

        x = relative(np.random.default_rng(23).normal(size=(40, 8)))
        loss, center, labels = balanced_kmeans(x)
        np.testing.assert_array_equal(np.bincount(labels), [10] * 4)
        np.testing.assert_array_equal(balanced_kmeans(x)[2], labels)
        np.testing.assert_allclose(center, [x[labels == g].mean(0) for g in range(4)])
        self.assertAlmostEqual(loss, float(((x - center[labels]) ** 2).sum()))

    def test_original_partitions_and_nearest_center(self):
        from realv2.core import digest, read
        from .env_data import VALUE_ROOT, FEATURES, PRISM, lines, relative

        path = VALUE_ROOT / "prism"
        centers = read(path / "study.json")["centroids"]
        features = {
            digest(r["user_id"]): [r["stated_prefs"][k] for k in FEATURES]
            for r in lines(PRISM / "survey.jsonl")
        }
        fit = read(path / "prism_train.json")
        judge = read(path / "prism_judge.json")
        held = [r for r in judge if r["validation"]]
        dev = read(path / "prism_dev.json")
        left = set()
        prompts = set()
        for group in [fit, [r for r in judge if not r["validation"]], held, dev]:
            ids = {r["user"] for r in group}
            requests = {r["id"] for r in group}
            self.assertTrue(left.isdisjoint(ids) and prompts.isdisjoint(requests))
            left.update(ids)
            prompts.update(requests)
            if group is fit:
                continue
            values = relative([features[r["user"]] for r in group])
            nearest = ((values[:, None, :] - np.array(centers)) ** 2).sum(-1).argmin(-1)
            np.testing.assert_array_equal(nearest, [r["group"] for r in group])
        self.assertEqual(len({r["user"] for r in fit}), 360)
        for g in range(4):
            self.assertEqual(len({r["user"] for r in held if r["group"] == g}), 50)
            self.assertGreaterEqual(sum(r["group"] == g for r in held), 150)
            self.assertEqual(sum(r["group"] == g for r in dev), 60)

    def test_fallback_units(self):
        from .env_data import VALUE_ROOT
        from realv2.core import read

        p = VALUE_ROOT / "helpsteer"
        if not (p / "audit.json").exists():
            self.skipTest("No fallback")
        self.assertTrue(
            guards.fallback_allowed(read(VALUE_ROOT / "prism/screen.json")["judge"])
        )
        rows = read(p / "prism_judge.json")
        hold = {r["id"] for r in rows if r["validation"]}
        self.assertTrue(hold.isdisjoint({r["id"] for r in rows if not r["validation"]}))
        self.assertTrue(
            hold.isdisjoint({r["id"] for r in read(p / "prism_train.json")})
        )
        self.assertIsNone(read(p / "audit.json")["prism_judge"]["users"])
        for g in range(4):
            self.assertGreaterEqual(
                len({r["id"] for r in rows if r["validation"] and r["group"] == g}), 150
            )
        self.assertTrue(all(r["high"] > r["low"] for r in rows))
