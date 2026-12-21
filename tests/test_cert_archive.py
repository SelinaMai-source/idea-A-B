"""Archive-search contract checks on CPU fixtures with no model or benchmark calls."""

import ast
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from cert_rsi import archive as a
from cert_rsi.infer import digest
from cert_rsi.initial import seeds


def graph(i, score=0.5, parent=None):
    return {
        "id": str(i),
        "score": score,
        "parent": parent,
        "round": 0,
        "description": f"strategy {i}",
        "code": f"def solve(task):\n    return llm('draft {i}' + task)",
    }


def response(name=None, text=None):
    if text is None:
        text = (
            f"<modification>strategy {name}</modification>\n"
            f"<graph>def solve(task):\n    return llm('draft {name}' + task)</graph>"
        )
    return {
        "text": text,
        "input_tokens": 20,
        "output_tokens": 11,
        "seconds": 0.5,
        "truncated": False,
    }


def fit(ok):
    return {
        "pass_at_1": 0.5 if ok else 0.0,
        "status": {"failed": 12 if ok else 24},
        "totals": {"tokens": 617, "seconds": 9.5},
    }


EXAMPLES = [
    {
        "prompt": "issue",
        "answer": "leader draft",
        "passed": False,
        "status": "failed",
        "tests": "forbidden hidden data",
    }
]


class ArchiveTests(unittest.TestCase):
    def test_bernoulli_bootstrap_and_dgm_probabilities(self):
        self.assertEqual(a.fitness(0), (0, 0, 0))
        self.assertEqual(a.fitness(1), (1, 1, 1))
        self.assertEqual(a.fitness(0.5), (7 / 24, 12 / 24, 17 / 24))
        archive = [graph("base"), graph(1, 0.5, "base"), graph(2, 0.6, "base")]
        w = a.dgm_distribution(archive)
        scores = np.array([0.5 / 3, 0.5, 1 / (1 + np.exp(-1.0))])
        np.testing.assert_allclose(w, scores / scores.sum())

    def test_adas_two_successive_model_revisions_use_previous_graph(self):
        archive = [graph("base")] + [
            {**row, "id": str(i), "round": 0, "score": i / 24}
            for i, row in enumerate(seeds())
        ]
        with patch.object(
            a,
            "request",
            side_effect=[[response(i)] for i in ("draft", "first", "second")],
        ) as model:
            probe = Mock(return_value=fit(True))
            row = a.propose("ADAS", archive, EXAMPLES, 91, count=1, fit_check=probe)[0]
        inputs = [c.args[0][0] for c in model.call_args_list]
        self.assertEqual(model.call_count, 3)
        self.assertIn("SelfConsistency", inputs[0])
        self.assertIn("First revision", inputs[1])
        self.assertIn("draft draft", inputs[1])
        self.assertIn("Second revision", inputs[2])
        self.assertIn("draft first", inputs[2])
        self.assertIn("draft second", row["code"])
        self.assertEqual(row["id"], digest(ast.dump(ast.parse(row["code"])))[:20])
        self.assertEqual(probe.call_count, 1)
        self.assertTrue(row["valid"])
        self.assertEqual(row["optimizer_tokens"], 93)
        self.assertEqual(row["debug_fit_count"], 0)
        self.assertNotIn("forbidden hidden data", " ".join(inputs))
        self.assertNotIn("leader draft", json.dumps(row, allow_nan=False))

    def test_adas_debug_costs_are_separate_from_final_fit(self):
        probe = Mock(side_effect=[fit(False), fit(True)])
        outputs = [[response(i)] for i in ("one", "two", "bad", "repaired")]
        with patch.object(a, "request", side_effect=outputs) as model:
            row = a.propose("ADAS", [graph(0)], [], 42, count=1, fit_check=probe)[0]
        self.assertIn("No fit tasks passed", model.call_args.args[0][0])
        self.assertEqual(probe.call_count, 2)
        self.assertEqual(row["optimizer_tokens"], 124)
        self.assertEqual(row["optimizer_seconds"], 2.0)
        self.assertEqual(row["debug_fit_count"], 1)
        self.assertEqual(row["debug_fit_tokens"], 617)
        self.assertEqual(row["debug_fit_seconds"], 9.5)
        self.assertIn("draft bad", row["debug_attempts"][0]["candidate"]["code"])
        self.assertIn("draft repaired", row["code"])

    def test_novelty_ignores_variable_names_and_debug_is_bounded(self):
        g = graph("same")
        g["code"] = "def solve(task):\n    a = llm(task)\n    return a"
        duplicate = response(
            text="<graph>def solve(task):\n    b = llm(task)\n    return b</graph>"
        )
        probe = Mock()
        with patch.object(a, "request", return_value=[duplicate]) as model:
            row = a.propose("ADAS", [g], [], 17, count=1, fit_check=probe)[0]
        probe.assert_not_called()
        self.assertEqual(model.call_count, 5)
        self.assertFalse(row["valid"])
        self.assertIn("identical", row["error"])
        self.assertEqual(row["code"], "")

    def test_dgm_uses_actual_parent_failure_and_rewrite(self):
        parent = graph("parent")
        logs = Mock(
            return_value=[
                {"passed": False, "answer": "parent answer", "status": "format"}
            ]
        )
        fit_probe = Mock()
        request_change = response(text="<change>validate function signature</change>")
        with patch.object(
            a, "request", side_effect=[[request_change] * 2, [response(2), response(3)]]
        ) as model:
            results = a.propose(
                "DGM",
                [parent],
                EXAMPLES,
                17,
                count=2,
                fit_check=fit_probe,
                parent_feedback=logs,
            )
        logs.assert_called_once_with(parent)
        fit_probe.assert_not_called()
        for p in model.call_args_list[0].args[0]:
            self.assertIn("parent answer", p)
            self.assertNotIn("leader draft", p)
        for p in model.call_args_list[1].args[0]:
            self.assertIn("validate function signature", p)
            self.assertIn(parent["code"], p)
        for row in results:
            self.assertTrue(row["valid"])
            self.assertEqual(row["parent"], parent["id"])
            self.assertEqual(row["optimizer_tokens"], 62)
            self.assertEqual(
                [c["phase"] for c in row["trace"]["calls"]], ["diagnose", "rewrite"]
            )
            self.assertNotIn("parent answer", json.dumps(row, allow_nan=False))

    def test_adas_rotating_archive_fits_context(self):
        history = [graph(i, i / 60) for i in range(56)]
        for r in history:
            r["code"] = r["code"].replace("draft", "draft" * 220)
        with patch.object(
            a, "request", return_value=[response(i) for i in range(5)]
        ) as model:
            out = a.propose("ADAS", history, EXAMPLES, 88)
        self.assertTrue(all(r["valid"] for r in out))
        for call in model.call_args_list:
            for p in call.args[0]:
                self.assertLess(len(p.encode()), 9250)
                self.assertIn("Graph 0", p)
