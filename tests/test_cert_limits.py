"""Exercise the disk request protocol with a CPU-only, scripted server."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cert_rsi import execution, infer


def reply(prompt):
    return {
        "text": "def f(): return 1" if prompt == "ok" else "draft " + prompt,
        "input_tokens": 10,
        "output_tokens": 3,
        "seconds": 0.5,
        "truncated": False,
    }


class RequestLimits(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(infer, "HOME", self.home))
        self.enterContext(patch.object(execution, "HOME", self.home))
        self.save = infer.save
        self.jobs = []
        self.error = None
        self.bad_key = False
        self.enterContext(patch.object(infer, "save", side_effect=self.server))

    def server(self, src, job):
        self.assertEqual(src.parent, self.home / "requests")
        self.assertEqual(src.stem, infer.digest(job))
        self.jobs.append(job)
        prompts = job["prompts"]
        result = {"key": "wrong" if self.bad_key else src.stem}
        if self.error:
            result["error"] = self.error
        elif any(p in {"long", "also-long"} for p in prompts):
            result["error"] = "prompt too long"
        else:
            result["outputs"] = [reply(p) for p in prompts]
        self.save(self.home / "responses" / src.name, result)

    def test_normal_request_unchanged(self):
        outputs = infer.request(["a", "b"], limit=256, seed=47, sample=True, system="s")
        self.assertEqual(outputs, [reply("a"), reply("b")])
        self.assertEqual(len(self.jobs), 1)
        self.assertEqual(self.jobs[0]["seed"], 47)
        self.assertEqual(self.jobs[0]["system"], "s")
        self.assertEqual(self.jobs[0]["limit"], 256)
        self.assertTrue(self.jobs[0]["sample"])

    def test_two_sample_rejections_keep_order_and_cost(self):
        batch = ["a", "long", "b", "c", "also-long", "d", "e"]
        kwargs = {"limit": 99, "sample": True, "seed": 42, "system": "s"}
        out = infer.request(batch, **kwargs)
        bad = {
            "text": "",
            "seconds": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "truncated": True,
        }
        self.assertEqual(
            out, [bad if i in (1, 4) else reply(p) for i, p in enumerate(batch)]
        )
        generated = []
        for job in self.jobs:
            self.assertTrue(job["sample"])
            self.assertEqual((job["system"], job["limit"]), ("s", 99))
            if not set(job["prompts"]) & {"long", "also-long"}:
                generated.extend(job["prompts"])
        self.assertEqual(generated, ["a", "b", "c", "d", "e"])
        self.assertLessEqual(len(self.jobs), 2 * len(batch) - 1)
        self.jobs.clear()
        self.assertEqual(infer.request(batch, **kwargs), out)
        self.assertEqual(self.jobs, [])

    def test_single_greedy_rejection(self):
        (item,) = infer.request(["long"])
        self.assertEqual(item["workflow_status"], "workflow_error")
        self.assertEqual(item["calls"], 0)
        self.assertEqual(
            item["seconds"] + item["input_tokens"] + item["output_tokens"], 0
        )

    def test_unrelated_errors_and_wrong_keys_are_not_bisected(self):
        self.error = "other prompt too long"
        with self.assertRaisesRegex(RuntimeError, self.error):
            infer.request(["a", "b"])
        self.error = None
        self.bad_key = True
        with self.assertRaises(RuntimeError):
            infer.request(["long", "b"])
        self.assertEqual(len(self.jobs), 2)

    @unittest.skipUnless(
        sys.platform == "linux" and os.geteuid() == 0, "isolated Linux worker required"
    )
    def test_earlier_calls_count_and_siblings_complete(self):
        program = {
            "id": "flow",
            "code": "def solve(task):\n    draft=llm('first '+task)\n    return llm(task)\n",
        }
        tasks = [
            {"id": str(i), "prompt": p, "tests": "assert f()==1"}
            for i, p in enumerate(["long", "ok", "long"])
        ]
        rows = execution.evaluate(program, tasks, seed=17)
        self.assertEqual(
            [r["status"] for r in rows], ["workflow_error", "pass", "workflow_error"]
        )
        self.assertEqual([r["calls"] for r in rows], [1, 2, 1])
        self.assertEqual([r["seconds"] for r in rows], [0.5, 1.0, 0.5])
        self.assertEqual([r["tokens"] for r in rows], [13, 26, 13])
        self.assertEqual(sum(r["cached_calls"] for r in rows), 1)
        cache = self.home / "runs/17/prefix"
        self.assertFalse((cache / f"{infer.digest('long')}.json").exists())
        self.assertTrue((cache / f"{infer.digest('ok')}.json").exists())
        self.jobs.clear()
        self.assertEqual(execution.evaluate(program, tasks, seed=17), rows)
        self.assertFalse(self.jobs)

    @unittest.skipUnless(
        sys.platform == "linux" and os.geteuid() == 0, "isolated Linux worker required"
    )
    def test_other_service_error_has_no_evaluation_cache(self):
        self.error = "unavailable"
        with self.assertRaisesRegex(RuntimeError, self.error):
            execution.evaluate(
                {"id": "failed", "code": "def solve(task): return llm(task)"},
                [{"id": "1", "prompt": "ok", "tests": "assert f()==1"}],
                17,
            )
        self.assertFalse(list((self.home / "runs").rglob("*.json")))


if __name__ == "__main__":
    unittest.main()
