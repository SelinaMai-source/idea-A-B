"""Small benign programs only. No network clients, datasets, model or GPU."""

import os
import subprocess
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from cert_rsi.sandbox import run_tests, run_workflow


class FailClosed(unittest.TestCase):
    def test_missing_privilege_never_launches(self):
        with (
            patch("os.geteuid", return_value=65534),
            patch("subprocess.Popen") as start,
        ):
            self.assertEqual(run_tests("pass", "assert True")["status"], "error")
            self.assertEqual(run_workflow("pass", "t", str)["status"], "error")
            start.assert_not_called()


@unittest.skipUnless(
    sys.platform == "linux" and os.geteuid() == 0, "isolated Linux worker required"
)
class SandboxTests(unittest.TestCase):
    def test_assertions_and_invoked_check(self):
        source = """from typing import List
import math, string, re
from itertools import chain
from fractions import Fraction
from collections import Counter
def size(xs: List[str]):
    letters = chain.from_iterable(re.findall('[a-z]',s) for s in xs)
    return math.ceil(Fraction(Counter(letters)['a'],2))
"""
        harness = "def check(candidate):\n    assert candidate(['abcd', 'aaa']) == 2\n"
        result = run_tests(source, harness + "check(size)")
        self.assertEqual(set(result), {"passed", "status", "elapsed"})
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["status"], "pass")
        self.assertFalse(run_tests(source, harness)["passed"])
        self.assertFalse(run_tests(source, "assert size(['a']) == 2")["passed"])

    def test_exit_and_empty_checks_do_not_pass(self):
        source = "def twice(n): return n*2"
        for code, checks in [
            ("import sys\nsys.exit(0)\n" + source, "assert twice(1)==2"),
            (source, ""),
            (source, "pass"),
            (source, "if False:\n    assert twice(1)==2"),
            (source, "assert twice(1)==2\nassert twice(1)==3"),
            ("def twice(", "assert twice(1)==2"),
        ]:
            self.assertFalse(run_tests(code, checks)["passed"])

    def test_workflow_pipes_only_and_temporary_root(self):
        original = subprocess.Popen
        child = {}

        def launch(*args, **kw):
            proc = original(*args, **kw)
            child.update(pid=proc.pid, kwargs=kw)
            return proc

        def status(pid):
            return dict(
                line.split(":", 1)
                for line in Path(f"/proc/{pid}/status").read_text().splitlines()
            )

        def invoke(op, value):
            child["status"] = status(child["pid"])
            child["empty"] = not any(Path(child["kwargs"]["cwd"]).iterdir())
            return value.upper()

        parent = status(os.getpid())
        with patch("subprocess.Popen", side_effect=launch):
            row = run_workflow(
                "def solve(task): return llm(task)", "abcd", invoke, timeout=3
            )
        self.assertEqual(row["answer"], "ABCD", row)
        info = child["status"]
        for key in ("Uid", "Gid"):
            self.assertEqual(info[key].split(), ["65534"] * 4)
        self.assertFalse(info["Groups"].strip())
        self.assertEqual(int(info["CapEff"], 16), 0)
        self.assertEqual(int(info["NoNewPrivs"]), 1)
        self.assertEqual(int(info["Seccomp"]), 2)
        if "Seccomp_filters" in parent:
            self.assertGreater(
                int(info["Seccomp_filters"]), int(parent["Seccomp_filters"])
            )
        kwargs = child["kwargs"]
        self.assertTrue(kwargs["close_fds"])
        self.assertEqual(set(kwargs["env"]), {"LC_ALL", "CUDA_VISIBLE_DEVICES"})
        self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
        self.assertTrue(child["empty"])
        self.assertFalse(Path(kwargs["cwd"]).exists())

    def test_two_independent_call_budgets_and_nested_checks(self):
        invocations = []

        def invoke(op, *args):
            invocations.append(op)
            if op == "llm":
                return "def twice(x): return x*2"
            return run_tests(*args)["passed"]

        code = """def solve(task):
    text=llm(task)
    if not test(text, 'assert twice(2)==4'): return 'wrong'
    if test(text, 'assert twice(0)==5'): return 'wrong'
    return text
"""
        result = run_workflow(code, "double", invoke, timeout=4, max_calls=1)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["answer"], "def twice(x): return x*2")
        self.assertEqual(invocations, ["llm", "test", "test"])
        for source, expected in [
            ("return llm('x'*12001)", 0),
            ("return llm(task)+llm(task)", 1),
            ("return str([test(task,task) for _ in range(3)])", 2),
        ]:
            callback = Mock(
                side_effect=lambda op, *args: "text" if op == "llm" else True
            )
            row = run_workflow(
                "def solve(task): " + source, "demo", callback, timeout=3, max_calls=1
            )
            self.assertEqual((row["status"], row["answer"]), ("error", ""))
            self.assertEqual(callback.call_count, expected)

    def test_deadlines_and_invalid_callback_replies(self):
        code = "def solve(task): return llm(task)"
        self.assertEqual(
            run_tests("def f(): return 1", "assert f()==1", 0.00001)["status"],
            "timeout",
        )
        release = threading.Event()
        try:
            row = run_workflow(code, "ignored", lambda *_: release.wait(2), timeout=0.5)
            self.assertEqual(row["status"], "timeout")
            self.assertLess(row["elapsed"], 1.8)
        finally:
            release.set()
        wrong = run_workflow(code, "ignored", lambda *_: True, timeout=3)
        self.assertEqual(wrong["status"], "error")

    def test_parallel_calls_are_isolated(self):
        def evaluate(i):
            result = run_workflow(
                "def solve(task): return llm(task)",
                str(i),
                lambda _, x: x * 2,
                timeout=4,
            )
            return result["answer"]

        with ThreadPoolExecutor(max_workers=6) as workers:
            self.assertEqual(
                list(workers.map(evaluate, range(12))), [str(i) * 2 for i in range(12)]
            )
