"""Isolated synthetic integration test. Never submit a generation request."""

import io
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from cert_rsi import audit, compare, report
from cert_rsi.infer import read, save
from cert_rsi.measure import BASE, summary
from cert_rsi.search import METHODS


class Pipeline(TestCase):
    def test_frozen_two_stage(self):
        with (
            TemporaryDirectory() as tmp,
            ExitStack() as stack,
            redirect_stdout(io.StringIO()),
        ):
            home = Path(tmp)
            results = home / "public"
            dest = results / "seed17"
            root = home / "runs" / "17"
            for m in [audit, report, compare]:
                stack.enter_context(patch.object(m, "HOME", home))
                stack.enter_context(patch.object(m, "RESULTS", results))

            def tasks(part, count):
                return [{"id": f"{part}-{i}"} for i in range(count)]

            fit = tasks("fit", 24)
            ood = tasks("transfer", 164)
            blocks = [(fit, tasks(f"block{k}", 64)) for k in range(10)]
            stack.enter_context(patch.object(audit, "split_mbpp", return_value=blocks))
            stack.enter_context(patch.object(audit, "load_humaneval", return_value=ood))

            def evaluate(p, items, seed):
                target = 12 if len(items) == 24 else 10
                if p["id"] != BASE["id"]:
                    target += 4 if len(items) == 24 else -1
                return [
                    {
                        "task_id": item["id"],
                        "passed": i < target,
                        "status": "pass" if i < target else "fail",
                        "risk": False,
                        "tokens": 2,
                        "input_tokens": 1,
                        "output_tokens": 1,
                        "seconds": 0.01,
                        "eval_seconds": 0.01,
                        "calls": 1,
                        "truncated": False,
                    }
                    for i, item in enumerate(items)
                ]

            stack.enter_context(patch.object(audit, "evaluate", side_effect=evaluate))
            base = {}
            for key, items in [
                ("fit", fit),
                ("ood", ood),
                *[(f"cert-{k}", pair[1]) for k, pair in enumerate(blocks)],
            ]:
                values = evaluate(BASE, items, 17)
                save(root / "Base" / f"{key}.json", values)
                base[key] = summary(values)
            save(
                dest / "Base/metrics.json",
                {"metrics": base, "overall_cost": {"tokens": 1656}},
            )
            for method in METHODS:
                rounds = []
                for i in range(10):
                    candidates = [
                        {
                            "slot": j,
                            "round": i + 1,
                            "id": f"m{i}-{j}",
                            "parent": BASE["id"],
                            "code": "private marker",
                            "valid": j == 0,
                            "score": 16 / 24,
                            "optimizer_tokens": 2,
                            "optimizer_seconds": 0.2,
                        }
                        for j in range(5)
                    ]
                    rounds.append(
                        {
                            "round": i + 1,
                            "incumbent": BASE["id"] if not i else "m0-0",
                            "selected": "m0-0",
                            "candidates": candidates,
                        }
                    )
                save(
                    root / method / "frozen.json",
                    {
                        "seed": 17,
                        "method": method,
                        "fit_tasks": [t["id"] for t in fit],
                        "initial": [dict(BASE, score=0.5)],
                        "rounds": rounds,
                        "final": "m0-0",
                    },
                )
                record = audit.audit(method, 17)
                self.assertEqual(record["regressions"], 1)
                self.assertEqual(record["valid_slots"], 10)
                self.assertEqual(record["expense"]["optimizer"]["tokens"], 100)
                self.assertNotIn(
                    "private marker", (dest / method / "metrics.json").read_text()
                )
                if method == "AFlow":
                    report.report(method, 17)
                    self.assertTrue((dest / method / "curve.png").is_file())
            self.assertFalse((root / "net_gain.json").exists())
            report.report("all", 17)
            compare.compare(17)
            gate = read(root / "net_gain.json")
            self.assertTrue(gate["complete"])
            self.assertFalse(gate["passed"])
            self.assertTrue((dest / "phase2/REPORT.md").is_file())
            self.assertEqual(
                len(read(dest / "phase2/metrics.json")["paths"]["AFlow"]), 6
            )
            self.assertTrue(
                all((root / m / "decisions.json").exists() for m in METHODS)
            )
            frozen = read(root / "AFlow/frozen.json")
            frozen["rounds"][0]["selected"] = BASE["id"]
            save(root / "AFlow/frozen.json", frozen)
            with self.assertRaisesRegex(ValueError, "decision drift"):
                audit.Archive("AFlow")
