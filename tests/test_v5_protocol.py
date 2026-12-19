"""Offline integration with synthetic observations confined to temporary directories."""

import copy
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from suite4.core import result
from suite5 import core, publish, report
from suite5.relay import ORDER, ROOT, read, write


class Protocol(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Path(temp.name)
        self.src = {"fixture": "fixture"}
        self.key = core.source_id(self.src)
        self.calls = []

    def fake(self, j):
        self.calls.append((j.seed, j.rev))
        if j.seed == 17 and j.rev == 0:
            return {"blocked": ["pilot"], "retryable": True}
        s = core.target_spec(j.spec, j.split == "test")
        metrics = s["metrics"]
        scores = {name: {} for name in core.methods(s)}
        units = {}
        for k, sign in metrics.items():
            units[k] = {"ids": ["one", "one", "two", "three"]}
            for i, m in enumerate(scores):
                v = sign * (1 - i * (1 + j.seed % 7) / 100)
                scores[m][k] = v
                units[k][m] = [v, v, v, v]
        return result(
            scores,
            dict.fromkeys(s["mechanisms"], True),
            {"source": "synthetic"},
            units=units,
        )

    def run_stage(self, stage, panel=None):
        return core.process(
            core.config(stage),
            self.store / "runs" / stage / self.key,
            panel or self.fake,
            self.src,
        )

    def test_data_and_language_contract(self):
        self.assertEqual(os.getenv("CUDA_VISIBLE_DEVICES"), "")
        self.assertEqual(list(ORDER), ["03", "10", "05"])
        files = list((ROOT / "suite5").glob("*.py"))
        files += (
            list(ROOT.glob("*_v5.sh"))
            + list(ROOT.glob("*_v5.md"))
            + list(ROOT.glob("ICML2027_V5*.md"))
        )
        for k, folder in ORDER.items():
            self.assertEqual(len(core.config(k)["seeds"]), 3 if k == "10" else 5)
            self.assertTrue(core.sources(k))
            files += list((ROOT / folder).glob("*_v5.*"))
        banned = re.compile(
            r"(?i)\b(financ(e|ial)|trading|traders?|arbitrage|stocks?|liquidity|portfolios?|sharpe|drawdowns?|microstructure|hedging|market[- ]making|order[- ]book|backtest\w*|slippage|brokerage|black.scholes|trades?|pnl)\b|金融|交易|股票|回撤|市场微观结构"
        )
        for f in files:
            self.assertNotRegex(f.read_text(), banned, f.name)

    def test_three_smoke_failures_keep_test_closed(self):
        def reversed_score(j):
            row = self.fake(j)
            if row.get("scores"):
                k = j.spec["primary"]
                row["scores"][j.spec["ablations"][0]][k] = 99 * j.spec["metrics"][k]
            return row

        data = self.run_stage("03", reversed_score)
        self.assertEqual(self.calls, [(17, 0), (17, 1), (17, 2)])
        self.assertFalse(list(self.store.rglob("freeze.json")))
        self.assertIn("exceeds full", data["failed"][0])
        core.validate(data)
        self.assertFalse(data["statistics"]["cvar5"]["contrasts"])
        folder = self.store / ORDER["03"]
        publish.render(folder, data)
        self.assertEqual(len(publish.verify(folder)), 7)
        self.assertIn("test split stays locked", report.report(data))

    def test_nonretryable_failure_and_no_invented_scores(self):
        data = self.run_stage(
            "10", lambda j: {"blocked": ["judge"], "details": {"check": False}}
        )
        core.validate(data)
        self.assertEqual(len(data["dev"]), 1)
        self.assertFalse(data["statistics"])
        folder = self.store / ORDER["10"]
        publish.render(folder, data)
        self.assertEqual(len(publish.verify(folder)), 6)
        self.assertNotIn("Paired effects", report.report(data))

    def test_resume_after_test_interruption_and_check_integrity(self):
        def interrupted(j):
            if j.seed == 123:
                raise InterruptedError
            return self.fake(j)

        with self.assertRaises(InterruptedError):
            self.run_stage("05", interrupted)
        run = self.store / "runs" / "05" / self.key
        self.assertEqual(read(run / "freeze.json")["revision"], 1)
        data = self.run_stage("05")
        self.assertEqual([s for s, r in self.calls], [17, 17, 42, 123, 2026, 777, 999])
        self.assertEqual(self.run_stage("05"), data)
        self.assertEqual(len(self.calls), 7)
        core.validate(data)
        with self.assertRaises(ValueError):
            core.process(data["spec"], run, self.fake, {"updated": "source"})
        changed = copy.deepcopy(data)
        changed["test"][0]["scores"]["CATE-DOS"]["soup_gain"] += 1
        with self.assertRaises(ValueError):
            core.validate(changed)
        freeze = read(run / "freeze.json")
        write(run / "freeze.json", {**freeze, "revision": 2})
        with self.assertRaisesRegex(RuntimeError, "locked configuration changed"):
            self.run_stage("05")

    def test_clustered_reporting_verification_and_summary(self):
        data = self.run_stage("10")
        self.assertEqual(len(data["test"]), 3)
        k = data["spec"]["primary"]
        t = data["statistics"][k]["contrasts"]["Base"]
        self.assertEqual(t["draws"], 10000)
        self.assertEqual(t["clusters"], 3)
        self.assertGreaterEqual(t["holm_p"], t["p"])
        self.assertNotIn("units", data["test"][0])
        folder = self.store / ORDER["10"]
        publish.render(folder, data)
        publish.verify(folder)
        with (
            patch.object(core, "STORE", self.store),
            patch.object(core, "sources", return_value=self.src),
        ):
            publish.verify(folder, local=True)
            seed = self.store / "runs" / "10" / self.key / "test-42.json"
            raw = read(seed)
            raw["units"][k]["Base"][0] += 1
            write(seed, raw)
            with self.assertRaises(ValueError):
                publish.verify(folder, local=True)
        bad = folder / "REPORT_v5.md"
        bad.write_text("incorrect")
        with self.assertRaisesRegex(ValueError, "text differs"):
            publish.verify(folder)
        summary, decision = report.aggregate(
            {"10": data, "05": self.run_stage("05"), "03": self.run_stage("03")}
        )
        for name in ORDER.values():
            self.assertIn(name + "/REPORT_v5.md", summary)
        self.assertIn("Across-study Holm", decision)
