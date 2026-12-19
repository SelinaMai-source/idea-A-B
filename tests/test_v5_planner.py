"""Planner CPU fixtures. No model access or official evaluations."""

import tempfile
import unittest
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from realv2.core import ROOT
from suite4.core import Job
from suite5.report import diagnostic_lines

p = import_module("11_CERT_RSI.planner_v5")


def job(root):
    spec = yaml.safe_load((ROOT / "11_CERT_RSI/config_v5.yaml").read_text())
    return Job("11", root, 17, 0, spec)


class Actor:
    def choose(self, prompt, options):
        return 0

    def episode(self, game):
        return {"won": True, "steps": [{"action": "take object"}]}

    def describe(self, prompt, label):
        return "pick up and place"


class PlannerTests(unittest.TestCase):
    def test_unique_forward_edits(self):
        history = [(0, 0, 0), (1, 0, 0)]
        j = job(Path("."))
        changes = p.propose(Actor(), j, history[-1], history, "", [])
        self.assertEqual(len(changes), len(set(changes)))
        self.assertFalse(set(changes) & set(history))
        for state in changes:
            self.assertEqual(state[-1], 0)
            self.assertEqual(
                sum(a != b for a, b in zip(state, history[-1], strict=True)), 1
            )

    def test_domain_harm_cannot_cancel(self):
        j = job(Path("."))
        fit = np.zeros((3, 16, 2, 2))
        observed = np.zeros((2, 64, 2, 2))
        observed[1, :, :, 0] = 1
        observed[1, :, 1, 1] = 0.1
        observed[0, :, 0, 1] = 0.3
        full = j.spec["full"]
        selection = {"mode": full, "stable": True, "fit_gain": 1.0}
        row = p.review(full, j, fit, observed, selection)
        self.assertTrue(row["gate"]["crossed"])
        self.assertEqual(row["gate"]["planned_horizon"], 128)
        with self.assertRaisesRegex(ValueError, "binary pairs"):
            p.review(full, j, fit, observed[:, :63], selection)
        self.assertTrue(row["harmful"])
        self.assertFalse(row["accepted"])

    def test_strict_transfer_and_domain_reversal(self):
        full = np.array([[[1.0, 0.1], [0.2, 0.0]]])
        other = np.array([[[0.0, 0.5], [0.4, 0.2]]])
        data = {"full": full, "No-EValue": other}
        self.assertIn(
            "overcooked success reversal against No-EValue",
            p.compare(data, "full", ["No-EValue"]),
        )
        data["No-EValue"] = full.copy()
        self.assertEqual(len(p.compare(data, "full", ["No-EValue"])), 2)

    def test_phase_pairing_before_model_call(self):
        calls = []

        def log(a, j, program, game, layout, seed, skill):
            calls.append((game, layout, seed))
            return [[1, 0], [1, 0]]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(p, "observe", side_effect=log),
        ):
            j = job(Path(tmp))
            for phase in ("fit", "cert", "transfer"):
                p.evaluate(Actor(), j, [(0, 0, 0), (2, 0, 1)], ["game"], phase, 0, "")
        self.assertEqual(calls[::2], calls[1::2])
        self.assertEqual(len({r[2] for r in calls}), 3)
        self.assertEqual(len({r[1] for r in calls}), 3)
        self.assertEqual(calls[-1][1], "counter_circuit")
        self.assertNotIn("forced_coordination", [r[1] for r in calls])

    def test_resume_and_nontrivial_rewrites(self):
        def tasks(label, n):
            return [Path(label) / str(i) / "game" for i in range(n)]

        parts = (tasks("learn", 48), tasks("validate", 192), tasks("reserved", 4))

        def observe(a, j, prog, game, layout, seed, skill):
            # Each simulated gain is task-dependent. Never score this as real data.
            route = prog[0] + prog[1]
            won = float(int(game.parent.name) % 4 < route)
            return [[won, 1.0 - won]] * 2

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(p, "split", return_value=parts),
            patch.object(p, "agent", side_effect=lambda j: nullcontext(Actor())),
            patch.object(p, "observe", side_effect=observe) as run,
        ):
            j = job(Path(tmp))
            before = p.panel(j)
            run.reset_mock()
            after = p.panel(j)
            self.assertEqual(before, after)
            self.assertEqual(run.call_count, 0)
            self.assertGreaterEqual(before["details"]["effective_rewrites"], 2)
            self.assertTrue(all(before["active"].values()))
            lines = diagnostic_lines(
                {"spec": j.spec, "dev": [before]}, [dict(before, seed=j.seed)]
            )
            self.assertIn("First crossing", "\n".join(lines))
            self.assertIn("145", "\n".join(lines))
            self.assertTrue(before["constraints"])  # tied controls must fail

    def test_impossible_crossing_budget_fails_before_agent(self):
        j = job(Path("."))
        j.spec["cert_per_round"] = 1
        with (
            patch.object(p, "split", return_value=([], [], [])),
            patch.object(p, "agent") as begin,
            self.assertRaisesRegex(ValueError, "too short"),
        ):
            p.panel(j)
        begin.assert_not_called()
