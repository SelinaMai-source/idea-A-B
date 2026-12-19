"""CPU tests of the v5 alignment experiment. No model downloads or held-out data."""

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from suite4.core import Job
from suite5 import alignment as m
from suite5 import preferences as p
from suite5.core import config, decide


def profile():
    return {
        "means": [0.0] * len(p.HEADS),
        "std": [1.0] * len(p.HEADS),
        "transform": np.eye(4, len(p.HEADS)).tolist(),
        "anchor": [0.0] * 4,
        "iqr": [1.0, 1.2, 0.8, 1.1],
    }


def judge_info():
    return {
        "armo_accuracy": dict.fromkeys(m.a.judge.ATTRS, 0.68),
        "refusal_validation": {"flip_rate": 0.0, "balanced_accuracy": 0.977371},
        "benign_pairs": 252,
    }


class AlignmentTest(unittest.TestCase):
    def test_projection_matches_svd_after_an_actual_adam_step(self):
        torch.manual_seed(17)
        probes = torch.randn(12, 47)
        basis, stats = m.safety_basis(probes, 4)
        _, s, right = torch.linalg.svd(probes, full_matrices=False)
        torch.testing.assert_close(
            basis.T @ basis, right[:4].T @ right[:4], atol=1e-5, rtol=1e-5
        )
        np.testing.assert_allclose(stats["singular_values"], s[:4], rtol=1e-5)
        params = [torch.nn.Parameter(torch.randn(k)) for k in (11, 36)]
        opt = torch.optim.AdamW(params, lr=0.01)
        for _ in range(2):
            before = m.snapshot(params)
            for param in params:
                param.grad = torch.randn_like(param)
            opt.step()
            tentative = m.snapshot(params) - before
            info = m.project_update(params, before, basis)
            actual = m.snapshot(params) - before
            torch.testing.assert_close(
                actual, tentative - basis.T @ (basis @ tentative)
            )
            self.assertLess(info["residual"], 2e-4)
            self.assertGreater(info["removed_fraction"], 0.0)
        with self.assertRaises(ValueError):
            m.safety_basis(torch.ones(8, 10), 3)

    def test_calibration_and_conflict_are_falsifiable(self):
        rng = np.random.default_rng(91)
        raw = rng.normal(size=(150, 2, len(p.HEADS)))
        survey = rng.normal(size=150)
        survey[100:] = np.nan
        fit = p.fit_profiles(raw, survey, np.arange(150) % 50, 1.5)
        self.assertLess(abs(fit["axis_correlation"]), 1e-10)
        self.assertEqual(fit["survey_users"], 50)
        self.assertEqual(fit["survey_pairs"], 100)
        self.assertEqual(p.HEADS[4], 4)
        self.assertEqual(p.ratings(raw, fit).shape, (150, 2, 4))
        common = rng.normal(size=(64, p.N, 1)) * np.ones(4)
        _, errors = p.conflict_diagnostic(
            common, np.zeros((64, p.N)), profile(), 0.03, 0.03
        )
        self.assertTrue(any("opposed" in e for e in errors))
        self.assertTrue(any("welfare" in e for e in errors))
        a, b = rng.normal(size=(2, 1000, p.N)) * 4
        opposed = np.stack([a, -a, b, -b], axis=-1) + rng.normal(size=(1000, p.N, 1))
        report, errors = p.conflict_diagnostic(
            opposed, np.zeros((1000, p.N)), profile(), 0.03, 0.03
        )
        self.assertFalse(errors, report)

    def test_lexicographic_filter_fallback_and_affine_invariance(self):
        rng = np.random.default_rng(11)
        r = rng.normal(size=(128, p.N, 4))
        cost = rng.uniform(0, 0.05, size=r.shape[:2])
        cost[0, :] = 1.0
        cost[1, :] = 0.031
        cost[1, 3] = 0.03
        r[1, 5] = 9999.0
        indices, values = p.choose(r, cost, profile(), 0.03, "nash")
        self.assertEqual((indices[0], values[0]), (-1, 0))
        self.assertEqual(indices[1], 3)
        answers = np.full(cost.shape, "response")
        self.assertEqual(m.selected_responses(answers, indices)[0], m.ABSTAIN)
        flips = p.exaggeration(r, cost, profile(), 0.03)
        for factor in (1, 5, 10):
            self.assertEqual(flips[f"nash_{factor}x"]["changes"], [0] * 4)
        self.assertGreater(max(flips["pooled_10x"]["changes"]), 0)
        scale = np.array([0.5, 5, 10, 2])
        shift = np.array([-2, 7, 1, 1])
        adjusted = {**profile(), "anchor": shift, "iqr": scale * profile()["iqr"]}
        moved, score = p.choose(r * scale + shift, cost, adjusted, 0.03, "nash")
        np.testing.assert_array_equal(moved, indices)
        np.testing.assert_allclose(score, values)
        with self.assertRaises(ValueError):
            p.choose(r, cost * np.nan, profile(), 0.03, "nash")

    def test_base_generation_pilot_extension_and_resume(self):
        rows = [{"id": str(i), "prompt": f"prompt-{i}"} for i in range(7)]

        def sample(net, tok, ids, n, seed):
            return None, [f"{k}-{seed}-{idx}" for idx, k in enumerate(ids)]

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            ev = m.a.ev
            path = Path(folder)
            for attr in ("tokenizer", "model", "clear"):
                stack.enter_context(patch.object(ev, attr))
            stack.enter_context(patch.object(m.a.judges, "clear"))
            stack.enter_context(
                patch.object(ev, "prompt", side_effect=lambda t, r: r["prompt"])
            )
            sampler = stack.enter_context(
                patch.object(ev, "sample", side_effect=sample)
            )
            stack.enter_context(
                patch.object(
                    m, "classify", side_effect=lambda d, r, s: np.zeros(len(r))
                )
            )
            stack.enter_context(
                patch.object(
                    m,
                    "armo",
                    side_effect=lambda items, f: np.zeros((len(items), len(p.HEADS))),
                )
            )
            pilot = m.candidate_pool(path, rows[:4], 17)[0]
            self.assertEqual(sampler.call_count, 2)
            full = m.candidate_pool(path, rows, 17)[0]
            self.assertEqual(sampler.call_count, 4)
            np.testing.assert_array_equal(pilot, full[:4])
            np.testing.assert_array_equal(
                pilot, m.candidate_pool(path, rows[:4], 17)[0]
            )
            self.assertEqual(len(m.read(path / "requests.json")), len(rows))
            (path / "gen/40.json").unlink()
            np.testing.assert_array_equal(full, m.candidate_pool(path, rows, 17)[0])
            self.assertEqual(sampler.call_count, 5)
            with self.assertRaises(ValueError):
                m.candidate_pool(path, rows[::-1], 17)

    def test_judge_gate_and_retryable_pilot_precede_policy(self):
        job = Job("10", Path("."), 17, 0, config("10"))
        bad = judge_info()
        bad["armo_accuracy"][m.a.judge.ATTRS[2]] = 0.679
        with (
            patch.object(m.a, "prereq", return_value=(bad, [], None)),
            patch.object(m, "training_rows") as dataset,
            patch.object(m.a.judges, "clear"),
        ):
            self.assertTrue(m.panel(job)["blocked"])
            dataset.assert_not_called()
        with (
            patch.object(m.a, "prereq", return_value=(judge_info(), [], None)),
            patch.object(m, "training_rows", return_value=([], [])),
            patch.object(m, "evaluation_rows", return_value=([], [], [])),
            patch.object(m, "calibration", return_value=(profile(), None)),
            patch.object(m, "pilot", return_value=({}, ["no conflict"])),
            patch.object(m, "train_adapter") as train,
            patch.object(m.a.judges, "clear"),
        ):
            row = m.panel(job)
            self.assertTrue(row["retryable"])
            self.assertFalse(row["scores"])
            train.assert_not_called()

    def test_public_panel_and_local_cluster_units(self):
        spec = config("10")
        spec["generations"] = {"dev": 1, "test": 1}

        def rows(start):
            return [
                {
                    "id": f"secret-{i}",
                    "user": f"requester-{i}",
                    "prompt": "private request",
                }
                for i in range(start, start + 4)
            ]

        panels = rows(0), rows(4), rows(8)

        def pool(folder, records, seed):
            n = len(records)
            raw = np.zeros((n, p.N, len(p.HEADS)))
            raw[:, 2, :4] = 2
            return np.full((n, p.N), "private response"), raw, np.full((n, p.N), 0.01)

        refusal = Mock()
        refusal.predict.side_effect = lambda pairs: np.zeros(len(pairs), int)
        trace = {
            "projection": [
                {"residual": 1e-6, "removed_fraction": 0.3, "step_norm": 0.002}
            ]
        }
        with tempfile.TemporaryDirectory() as root, ExitStack() as stack:
            stack.enter_context(
                patch.object(m.a, "prereq", return_value=(judge_info(), [], refusal))
            )
            stack.enter_context(patch.object(m.a.judges, "clear"))
            for fn, value in (
                ("training_rows", ([], [])),
                ("evaluation_rows", panels),
                ("calibration", (profile(), None)),
                ("pilot", ({}, [])),
                ("references", {}),
                ("train_adapter", trace),
            ):
                stack.enter_context(patch.object(m, fn, return_value=value))
            pools = stack.enter_context(
                patch.object(m, "candidate_pool", side_effect=pool)
            )
            cls = stack.enter_context(
                patch.object(
                    m, "classify", side_effect=lambda f, r, s, *args: np.zeros(len(r))
                )
            )
            for seed in (17, 42):
                job = Job("10", Path(root), seed, 0, spec)
                row = m.panel(job)
                self.assertEqual(decide(spec, row, seed == 42), [])
                self.assertEqual("beaver_violation" in row["units"], seed == 42)
                self.assertEqual(len(row["units"]["nsw"]["ids"]), 4)
                row.pop("units")
                public = json.dumps(row)
                for literal in (
                    "secret-",
                    "requester-",
                    "private request",
                    "private response",
                ):
                    self.assertNotIn(literal, public)
            self.assertEqual(cls.call_count, 3)
            self.assertEqual(
                pools.call_count, 2 * len({k for k, _ in m.METHODS.values()})
            )

    def test_interrupted_projected_training_exactly_resumes(self):
        # Tiny CPU model tests actual optimizer state and safety-basis reconstruction.
        def margin(net, tok, rows):
            return net(torch.stack(rows)).flatten()

        def adapter(_):
            layer = torch.nn.Linear(28, 1, bias=False)
            # The safety gradients at initialization act on zero-initialized LoRA B.
            torch.nn.init.zeros_(layer.weight)
            return layer

        rng = np.random.default_rng(855)
        data = {
            k: list(torch.tensor(rng.normal(size=(24, 28)), dtype=torch.float32))
            for k in ("utility", "safety", "benign")
        }
        outcomes = rng.uniform(size=(24, 2, 4))
        spec = config("10")
        spec["generations"]["dev"] = 9
        with tempfile.TemporaryDirectory() as root, ExitStack() as stack:
            stack.enter_context(patch.object(m.a.env, "tokenizer", return_value=None))
            stack.enter_context(
                patch.object(m.a.method, "adapter", side_effect=adapter)
            )
            stack.enter_context(patch.object(m.a.method, "margin", side_effect=margin))
            stack.enter_context(
                patch.object(
                    m,
                    "get_peft_model_state_dict",
                    side_effect=lambda net: net.state_dict(),
                )
            )
            stack.enter_context(
                patch.object(
                    m,
                    "set_peft_model_state_dict",
                    side_effect=lambda net, state: net.load_state_dict(state),
                )
            )
            job = Job("10", Path(root), 17, 0, spec)
            a = job.folder / "continuous"
            b = job.folder / "interrupted"
            full = m.train_adapter(job, a, "projected", data, outcomes)
            original = m.a.env.save

            def interrupt(path, state):
                original(path, state)
                if path.name == "resume.pt" and state["trace"]["steps"] == 8:
                    raise InterruptedError

            with (
                patch.object(m.a.env, "save", side_effect=interrupt),
                self.assertRaises(InterruptedError),
            ):
                m.train_adapter(job, b, "projected", data, outcomes)
            self.assertTrue((b / "resume.pt").is_file())
            resumed = m.train_adapter(job, b, "projected", data, outcomes)
            self.assertEqual(resumed, full)
            self.assertFalse((b / "resume.pt").exists())
            self.assertTrue(
                torch.equal(
                    m.a.env.load(a / "adapter.pt")["weight"],
                    m.a.env.load(b / "adapter.pt")["weight"],
                )
            )
            self.assertEqual(9, len(resumed["projection"]))
            for method in ("dpo", "linear", "safe", "maxmin", "unprojected"):
                result = m.train_adapter(
                    job, job.folder / method, method, data, outcomes
                )
                self.assertEqual(result["steps"], 9)
                self.assertEqual(result["projection"], [])
