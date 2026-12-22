"""CPU checks for the separate TextGrad follow-up, with no model calls."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from cert_rsi import prompts as p


class TextGradLimits(unittest.TestCase):
    def test_registered_run_and_engine_bounds(self):
        original = Path(p.__file__).resolve().parents[2] / "cert_run"
        with patch.dict(os.environ), patch.object(p, "HOME", original):
            os.environ.pop("CERT_TEXTGRAD_MAX_TOKENS", None)
            self.assertEqual(p._textgrad_limit(), 320)
            os.environ["CERT_TEXTGRAD_MAX_TOKENS"] = "1536"
            with self.assertRaisesRegex(ValueError, "fresh CERT_HOME"):
                p._textgrad_limit()
            for invalid in ("319", "2049", "abc"):
                os.environ["CERT_TEXTGRAD_MAX_TOKENS"] = invalid
                with self.assertRaises(ValueError):
                    p._textgrad_limit()

    @unittest.skipUnless((p.PACKAGES / "textgrad").exists(), "requires TextGrad")
    def test_two_stage_budget_and_truncation_charges(self):
        base = {"id": "base", "code": p._solver(p.CODE, []), "score": 0.0}
        fit = [{"prompt": "Task", "answer": "Try", "status": "wrong", "passed": False}]
        calls = []

        def ask(prompts, *, seed, limit, sample):
            calls.append((seed, limit))
            self.assertTrue(sample)
            self.assertEqual(len(prompts), 1)
            gradient = seed == 17
            text = (
                "Check boundary cases."
                if gradient
                else "<IMPROVED_VARIABLE>Verify boundary cases.</IMPROVED_VARIABLE>"
            )
            needed = 500 if gradient else 600
            return [
                {
                    "text": text,
                    "truncated": needed > limit,
                    "input_tokens": 10,
                    "output_tokens": min(needed, limit),
                    "seconds": 0.5,
                }
            ]

        with (
            TemporaryDirectory() as tmp,
            patch.object(p, "HOME", Path(tmp)),
            patch.object(p, "request", side_effect=ask),
            patch.dict(os.environ),
        ):
            os.environ.pop("CERT_TEXTGRAD_MAX_TOKENS", None)
            (old,) = p.propose("TextGrad", [base], fit, 17, count=1)
            self.assertEqual(calls, [(17, 320)])
            self.assertFalse(old["valid"])
            self.assertNotIn("max_tokens", old["prompt_state"])
            self.assertEqual(old["optimizer_tokens"], 330)
            for cap in (550, 1536):
                calls.clear()
                os.environ["CERT_TEXTGRAD_MAX_TOKENS"] = str(cap)
                (result,) = p.propose("TextGrad", [base], fit, 17, count=1)
                self.assertEqual(calls, [(17, cap), (18, cap)])
                state = result["prompt_state"]
                self.assertEqual(state["max_tokens"], cap)
                self.assertEqual(state["gradient_tokens"], 500)
                self.assertFalse(state["gradient_truncated"])
                self.assertEqual(state["update_truncated"], cap < 600)
                self.assertEqual(result["valid"], cap >= 600)
                self.assertEqual(result["optimizer_tokens"], 520 + min(cap, 600))
