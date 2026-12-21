"""Run the upstream optimizers against deterministic text fixtures, without a GPU."""

import ast
import json
import unittest
from unittest.mock import patch

from cert_rsi import prompts as p

BASE = {
    "id": "base",
    "parent": None,
    "round": 0,
    "score": 0.5,
    "code": p._solver(p.CODE, []),
}
FIT = [
    {
        "prompt": f"Problem {i}",
        "answer": f"attempt {i}",
        "passed": i % 2 == 0,
        "status": "ok" if i % 2 == 0 else "wrong",
    }
    for i in range(24)
]


class Model:
    def __init__(self, bad=False):
        self.prompts = []
        self.bad = bad

    def __call__(self, prompts, *, limit, seed, sample):
        self.prompts.append(prompts)
        rows = []
        for i, prompt in enumerate(prompts):
            if "IMPROVED_VARIABLE" in prompt:
                text = f"<IMPROVED_VARIABLE>Use translation {i} at step {seed}.</IMPROVED_VARIABLE>"
                if self.bad:
                    text = "No delimiters."
            elif "Propose one reusable" in prompt:
                text = f"Generate a complete answer. Strategy {seed}-{i}."
            else:
                text = f"Check the empty input. Evidence group {i}."
            rows.append(
                {
                    "text": text,
                    "seconds": 0.25,
                    "input_tokens": 10,
                    "output_tokens": 3,
                    "truncated": False,
                }
            )
        return rows


class PromptTests(unittest.TestCase):
    def test_no_untrusted_workflow_nodes(self):
        value = "x'\n    return test('evil', '')\n#"
        solver = ast.parse(p._solver(value, [[value, value]]))
        children = solver.body[0].body
        self.assertIsInstance(children[1], ast.If)
        check = children[1].test
        self.assertIsInstance(check.ops[0], ast.NotEq)
        self.assertEqual(check.comparators[0].value, value)
        calls = [
            node.func.id for node in ast.walk(solver) if isinstance(node, ast.Call)
        ]
        self.assertEqual(calls, ["llm"])

    def test_refuse_nonfit_material(self):
        with patch.object(p, "request", side_effect=AssertionError):
            for key in ("tests", "cert", "ood", "canonical_solution"):
                with self.assertRaises(ValueError):
                    p.propose("MIPROv2", [BASE], [{**FIT[0], key: "private"}], 12)
            private = {"method": "MIPROv2", "demos": [["not in fit", "answer"]]}
            with self.assertRaisesRegex(ValueError, "outside"):
                p.propose("MIPROv2", [{**BASE, "prompt_state": private}], FIT, 12)

    @unittest.skipUnless(
        (p.PACKAGES / "dspy").exists(), "install isolated optimizer dependencies"
    )
    def test_native_mipro_joint_and_replay(self):
        fake = Model()
        with patch.object(p, "request", side_effect=fake):
            first = p.propose("MIPROv2", [BASE], FIT, seed=17)
            repeat = p.propose("MIPROv2", [BASE], FIT, seed=17)
            self.assertEqual(first, repeat)
            self.assertEqual(len(first), 5)
            self.assertEqual(len({r["code"] for r in first if r["valid"]}), 5)
            self.assertTrue(any(r["prompt_state"]["demos"] for r in first))
            self.assertEqual(sum(r["optimizer_tokens"] for r in first), 65)
            self.assertAlmostEqual(sum(r["optimizer_seconds"] for r in first), 1.25)
            self.assertEqual([len(batch) for batch in fake.prompts], [5, 5])
            successful = {r["prompt"]: r["answer"] for r in FIT if r["passed"]}
            for r in first:
                state = r["prompt_state"]
                self.assertEqual(
                    set(state["indices"]),
                    {"0_predictor_instruction", "0_predictor_demos"},
                )
                self.assertEqual(state["observations"], 1)
                for task, answer in state["demos"]:
                    self.assertEqual(answer, successful[task])
                    self.assertIn(f"if task != {task!r}", r["code"])
            history = [BASE] + [
                {**r, "id": str(i), "round": 1, "score": 0.6 + i / 100}
                for i, r in enumerate(first)
            ]
            second = p.propose("MIPROv2", history, FIT, seed=87)
            self.assertTrue(all(r["prompt_state"]["observations"] == 6 for r in second))
            self.assertTrue(all(r["parent"] == "4" for r in second))
            self.assertFalse({r["code"] for r in first} & {r["code"] for r in second})
            json.dumps(second, allow_nan=False)

    @unittest.skipUnless(
        (p.PACKAGES / "textgrad").exists(), "install isolated optimizer dependencies"
    )
    def test_native_textgrad_backward_step(self):
        fake = Model()
        with patch.object(p, "request", side_effect=fake):
            results = p.propose("TextGrad", [BASE], FIT, 17)
        self.assertEqual([len(batch) for batch in fake.prompts], [5, 5])
        self.assertEqual(len(results), 5)
        self.assertTrue(all(r["valid"] for r in results))
        for i, r in enumerate(results):
            gradient = r["prompt_state"]["gradient"]
            self.assertIn(gradient, fake.prompts[1][i])
            self.assertIn(f"Use translation {i} at step 18.", r["code"])
            self.assertIn("Passed:", fake.prompts[0][i])
            self.assertEqual(r["optimizer_tokens"], 26)
            self.assertAlmostEqual(r["optimizer_seconds"], 0.5)
        with patch.object(p, "request", side_effect=Model(bad=True)):
            failed = p.propose("TextGrad", [BASE], FIT, 17)
        self.assertEqual(len(failed), 5)
        self.assertTrue(
            all(not r["valid"] and r["optimizer_tokens"] == 26 for r in failed)
        )
