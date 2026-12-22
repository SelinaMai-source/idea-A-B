"""Exercise the complete pilot decision and restart paths with synthetic tasks."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from cert_rsi import pilot as job
from cert_rsi import pilot_stats as s
from cert_rsi.infer import read, save


def tasks():
    return [
        {"subject": topic, "level": level, "id": f"held/{topic}/{level}/{i}"}
        for topic in ("a", "b") for level in (3, 4, 5) for i in range(3)
    ]


def panels(seed):
    fit = [{"id": f"fit/{seed}/{i}", "prompt": str(i)} for i in range(64)]
    return [(fit, [{"id": f"cert/{seed}/{k}/{i}"} for i in range(64)]) for k in range(10)]


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / "results"
        self.enterContext(patch.multiple(
            job, HOME=self.root, WORK=self.root, OUT=self.out, DESIGN=self.out / "design.json",
            guard=lambda: None, publish=lambda *args, **kw: None,
            search=self.search, evaluate=self.evaluate,
        ))
        self.enterContext(patch.multiple(job.data, transfer=tasks, blocks=panels))
        self.enterContext(redirect_stdout(io.StringIO()))
        p, c = s.split_transfer(tasks())
        self.assertEqual((len(p), len(c)), (6, 12))
        self.assertEqual((p, c), s.split_transfer(tasks()[::-1]))
        self.assertFalse({r["id"] for r in p} & {r["id"] for r in c})
        save(job.DESIGN, {"pilot": s.split_summary(p), "confirmation": s.split_summary(c)})
        self.improve = False
        self.scored = set()

    def search(self, method, seed):
        base = dict(job.BASE, score=0.5)
        best = base["id"]
        rounds = []
        for k in range(10):
            candidates = [
                {"slot": i, "valid": False, "id": f"skip-{i}"} for i in range(5)
            ]
            if k == 0:
                candidates[0] = {"slot": 0, "valid": True, "id": method + "-greedy", "score": 43/64}
                candidates[1] = {"slot": 1, "valid": True, "id": method + "-stable", "score": 42/64}
            if method == "TextGrad":
                for opt in candidates:
                    opt["prompt_state"] = dict(gradient_truncated=False, update_tokens=10)
            rounds.append({"incumbent": best, "round": k+1, "candidates": candidates,
                           "selected": method + "-greedy"})
            best = method + "-greedy"
        a = dict(method=method, seed=seed, initial=[base], rounds=rounds, final=best,
                 fit_tasks=[t["id"] for t in panels(seed)[0][0]])
        save(self.root / "runs" / str(seed) / method / "frozen.json", a)
        return a

    def evaluate(self, prog, rows, seed):
        name = prog["id"]
        stable = name.endswith("-stable")
        greedy = name.endswith("-greedy")
        if rows[0]["id"].startswith("held/"):
            required = (17,) if seed == 17 else s.CONFIRM
            for key in required:
                self.assertTrue((self.root / "runs" / str(key) / "lock.json").is_file())
            self.scored.add(seed)
            correct = range(3 if stable and self.improve else 1)
        else:
            correct = range(21, 64) if greedy else range(42 if stable else 32)
        return [
            {"task_id": t["id"], "passed": i in correct, "risk": False, "tokens": 2,
             "input_tokens": 1, "output_tokens": 1, "seconds": 1., "eval_seconds": 0.,
             "calls": 1, "truncated": False, "status": "pass" if i in correct else "fail"}
            for i, t in enumerate(rows)
        ]

    def test_tie_stops_and_restart_does_not_research(self):
        job.run("version")
        self.assertEqual(read(self.root / "completed.json")["gate"]["decision"], "NO-GO")
        self.assertEqual(self.scored, {17})
        with self.assertRaises(RuntimeError):
            job.authorize(42, "version")
        with patch.object(job, "search", side_effect=AssertionError):
            job.run("version")
        self.assertFalse((self.out / "confirmation").exists())

    def test_go_locks_all_confirmatory_paths(self):
        self.improve = True
        job.run("version")
        gate = read(self.root / "completed.json")["gate"]
        self.assertEqual(gate["decision"], "GO")
        self.assertEqual(gate["positive_distinct_edits"], 4)
        self.assertEqual(self.scored, {17, *s.CONFIRM})
        confirm = read(self.out / "confirmation/comparison.json")
        self.assertEqual(confirm["unit"], "seed")
        self.assertEqual(confirm["n_questions"], 12)
        self.assertEqual(confirm["comparisons"]["Original"]["p"], .25)
        self.assertEqual(confirm["comparisons"]["Original"]["p_holm"], 1)
        with self.assertRaises(RuntimeError):
            job.authorize(42, "new protocol")
        r = read(self.out / "seed17/metrics.json")["results"]
        for name in s.PRIMARY[1:]:
            r[name]["paths"][s.TARGET]["trajectory"][0]["ood_gain"] = 0
        self.assertEqual(s.gate(r)["decision"], "NO-GO")

    def test_partial_results_cannot_unlock(self):
        with self.assertRaises(RuntimeError):
            job.score(17, "version", {17: {}})
        with self.assertRaises(ValueError):
            s.gate({})
        with self.assertRaises(ValueError):
            s.paired({17: {}, 42: {}})
        self.assertFalse(self.scored)
