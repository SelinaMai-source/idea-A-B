"""AFlow optimizer tests. Every model request is replaced with a local fixture."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from cert_rsi import aflow


def graph(i, score, parent="base"):
    return {
        "code": f"def solve(task):\n    return llm('generate {i}' + task)\n",
        "id": str(i),
        "score": score,
        "parent": parent,
        "round": 0 if parent is None else 1,
        "description": f"alternative {i}",
    }


def reply(i, text=None):
    if text is None:
        text = (
            f"<modification>edit {i}</modification>\n<graph>\n"
            f"def solve(task):\n    return llm('variant {i}' + task)\n</graph>"
        )
    return {
        "text": text,
        "truncated": False,
        "input_tokens": 23,
        "output_tokens": 11,
        "seconds": 0.25,
    }


HISTORY = [graph("base", 0.4, None), graph(1, 0.6), graph(2, 0.1)]
LOGS = [
    {
        "prompt": f"example{i}",
        "answer": "private solution",
        "status": "failed",
        "passed": False,
        "tests": "secret label",
    }
    for i in range(9)
]


class AFlowTests(unittest.TestCase):
    def test_reference_parent_probabilities(self):
        nodes, weights = aflow.parent_distribution(
            HISTORY + [graph(3, 0.43), graph(4, 0.45), graph(1, 0.4)]
        )
        self.assertEqual([g["id"] for g in nodes], ["1", "4", "3", "base"])
        expected = np.exp(20 * np.array([0.50, 0.45, 0.43, 0.40]))
        np.testing.assert_allclose(weights, 0.075 + 0.7 * expected / expected.sum())
        self.assertEqual(aflow.parent_distribution(HISTORY[:1])[1].tolist(), [1.0])

    def test_fit_feedback_and_parent_memory(self):
        prompt = aflow._prompt(
            HISTORY[0], HISTORY, LOGS, np.random.default_rng(17), None
        )
        self.assertIn("improved 0.6000 alternative 1", prompt)
        self.assertIn("did not improve 0.1000 alternative 2", prompt)
        self.assertIn(HISTORY[0]["code"], prompt)
        self.assertEqual(prompt.count("<example>"), 3)
        self.assertNotIn("secret label", prompt)

    def test_batch_valid_cost_and_determinism(self):
        with patch.object(
            aflow, "request", return_value=[reply(i) for i in range(5)]
        ) as fake:
            batch = aflow.propose(HISTORY, LOGS, 17)
            self.assertEqual(batch, aflow.propose(HISTORY, LOGS, 17))
            self.assertEqual(fake.call_count, 2)
            self.assertEqual(
                fake.call_args.kwargs, {"seed": 17, "limit": 1024, "sample": True}
            )
        self.assertEqual(len(batch), 5)
        for entry in batch:
            self.assertTrue(entry["valid"])
            self.assertIn(entry["parent"], {"1", "2", "base"})
            self.assertEqual(entry["optimizer_tokens"], 34)
            self.assertEqual(entry["optimizer_seconds"], 0.25)
            self.assertEqual(aflow.validate(entry["code"]), entry["code"])
            self.assertNotIn(
                "private solution", json.dumps(entry["trace"], allow_nan=False)
            )

    def test_duplicate_repairs_and_explicit_failure(self):
        rows = [
            [reply(1), reply(1), reply(0, "<graph>" + HISTORY[0]["code"] + "</graph>")],
            [reply(2), reply(3, "<graph>def solve(task):\n return eval(task)</graph>")],
            [{**reply(4), "truncated": True}],
        ]
        with patch.object(aflow, "request", side_effect=rows) as fake:
            out = aflow.propose(HISTORY[:1], [], seed=42, count=3)
        self.assertEqual([len(call.args[0]) for call in fake.call_args_list], [3, 2, 1])
        self.assertEqual([row["valid"] for row in out], [True, True, False])
        self.assertEqual([row["optimizer_tokens"] for row in out], [34, 68, 102])
        self.assertEqual(out[-1]["error"], "truncated graph")
        self.assertEqual(out[-1]["code"], "")
        self.assertEqual(sum(r["optimizer_seconds"] for r in out), 1.5)
        self.assertNotIn("eval(task)", json.dumps(out))

    def test_complete_graph_with_five_calls(self):
        response = """<modification>compare two drafts before repair</modification>
<graph>
def solve(task: str) -> str:
    one = llm('Generate a solution ' + task)
    two = llm('Generate a second solution ' + task)
    ideas = llm('Review both ' + one + two + task)
    assertions = llm('Make public checks from ' + task)
    if test(one, assertions):
        return one
    if test(two, assertions):
        return two
    return llm('Revise the best draft ' + task + ideas + one + two)
</graph>"""
        code, _ = aflow._parse(response)
        self.assertEqual(code.count("llm("), 5)
        self.assertEqual(code.count("test("), 2)
        self.assertTrue(code.startswith("def solve(task):"))
        fenced, _ = aflow._parse("```python\n" + code + "\n```")
        self.assertEqual(code, fenced)

    def test_filter_rejects_unbounded_or_invalid_workflows(self):
        for body in (
            "import os\n    return llm(task)",
            "return llm(task).strip()",
            "return exec(task)",
            "return llm(other)",
            "return llm('fixed')",
            "return llm(task)\n    import os",
            "while True:\n        return llm(task)",
            "if test(task,task):\n        return llm(task)",
            "x = llm(task)\n    " * 5 + "return llm(task)",
            "ok = test(task,task)\n    " * 3 + "return llm(task)",
            "return llm(task)\n\nllm('unexpected')",
        ):
            with self.subTest(body=body), self.assertRaises(ValueError):
                aflow.validate("def solve(task):\n    " + body)
