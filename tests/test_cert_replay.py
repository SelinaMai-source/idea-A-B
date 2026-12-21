"""CPU replay invariants on small frozen records. No language model or transfer data."""

import copy
import json
import unittest
from collections import Counter
from unittest.mock import patch

from cert_rsi import policy
from cert_rsi.replay import PATHS, replay, replay_null


def batch(k, old, new, ids):
    return {
        "round": k,
        "incumbent": old,
        "selected": new,
        "candidates": [{"id": i, "valid": True} for i in ids]
        + [{"id": "invalid", "valid": False}],
    }


def frozen():
    return {
        "final": "c",
        "fit_tasks": [f"fit-{i}" for i in range(24)],
        "rounds": [
            batch(1, "base", "a", ["a", "b"]),
            batch(2, "a", "c", ["a", "b", "c"]),
            batch(3, "c", "c", []),
        ],
    }


def data(ident, part):
    if part == "fit":
        wins = {
            "base": [],
            "a": range(8),
            "b": [0, 6, 12, 18],
            "c": [0, 1, 6, 7, 12, 13, 18, 19, 20],
            "spike": [0, 1, 2],
        }[ident]
        n = 24
    elif part in ("cert-0", "cert-1"):
        wins = {"base": [], "a": [0], "b": [1], "c": range(16), "spike": [1]}[ident]
        n = 64
    else:
        raise AssertionError("Unexpected data request")
    return [
        {
            "task_id": f"{part}-{i}",
            "passed": i in wins,
            "risk": False,
            "tokens": {"a": 101, "b": 102, "c": 103}.get(ident, 100),
            "answer": "private answer",
        }
        for i in range(n)
    ]


class ReplayTests(unittest.TestCase):
    def test_freeze_all_choices_before_reading_cert_and_charge_logical_pairs(self):
        seen = Counter()

        def fetch(ident, part):
            seen[ident, part] += 1
            if part.startswith("cert-"):
                i = int(part.split("-")[1])
                self.assertEqual(choose.call_count, 5 * (i + 1))
            return data(ident, part)

        archive = frozen()
        unchanged = copy.deepcopy(archive)
        with patch.object(policy, "select", wraps=policy.select) as choose:
            results = replay(archive, fetch)
        self.assertEqual(archive, unchanged)
        self.assertEqual(tuple(results), PATHS)
        self.assertEqual(len(results), 6)
        self.assertEqual(max(seen.values()), 1)
        self.assertEqual([r["selected"] for r in results["Original"]], ["a", "c", "c"])
        self.assertEqual([r["choice"] for r in results["Original"]], ["a", "c", None])
        self.assertTrue(all(r["cert_tokens"] == 0 for r in results["Original"]))
        for name in ("Bonferroni", "Naive Holdout", "No-CSCV"):
            self.assertEqual(results[name][0]["choice"], "a")
            self.assertEqual(results[name][0]["cert_tokens"], 201 * 64)
        for name in ("No-EValue", "CERT-RSI"):
            self.assertEqual(results[name][0]["choice"], "b")
            self.assertEqual(results[name][0]["cert_tokens"], 202 * 64)
        self.assertEqual(results["No-EValue"][1]["incumbent"], "b")
        self.assertEqual(results["Naive Holdout"][1]["incumbent"], "a")
        self.assertEqual(results["CERT-RSI"][1]["incumbent"], "base")
        self.assertEqual(results["CERT-RSI"][1]["cert_tokens"], 203 * 64)
        self.assertEqual(results["No-EValue"][1]["cert_tokens"], 205 * 64)
        self.assertEqual(results["CERT-RSI"][1]["fit"]["excluded_rejections"], ["b"])
        self.assertEqual(results["No-CSCV"][1]["fit"]["excluded_rejections"], ["a"])
        self.assertEqual(results["No-EValue"][1]["rejected"], [])
        self.assertTrue(all(rows[-1]["selected"] == "c" for rows in results.values()))
        self.assertTrue(
            all(not rows[-1]["cert"]["evaluated"] for rows in results.values())
        )
        self.assertNotIn("private answer", json.dumps(results, allow_nan=False))

    def test_do_not_retest_rejections_or_certify_unstable_proposals(self):
        archive = {
            "rounds": [
                batch(1, "base", "spike", ["spike"]),
                batch(2, "spike", "spike", ["spike"]),
            ]
        }

        def fetch(ident, part):
            self.assertNotEqual(part, "cert-1")
            return data(ident, part)

        paths = replay(archive, fetch)
        for name in ("CERT-RSI", "No-EValue"):
            self.assertEqual([r["choice"] for r in paths[name]], [None, None])
            self.assertEqual(sum(r["cert_tokens"] for r in paths[name]), 0)
        self.assertFalse(paths["No-CSCV"][0]["accepted"])
        self.assertEqual(paths["No-CSCV"][1]["rejected"], ["spike"])
        self.assertIsNone(paths["Bonferroni"][1]["choice"])
        self.assertTrue(paths["Naive Holdout"][0]["accepted"])

    def test_check_reuse_and_request_order(self):
        for swap in (True, False):

            def drift(ident, part, swap=swap):
                rows = data(ident, part)
                if part == "cert-1" and ident == "c":
                    if swap:
                        rows.reverse()
                    else:
                        rows[0]["task_id"] = "cert-0-0"
                return rows

            with self.assertRaises(ValueError):
                replay(frozen(), drift)
        wrong = frozen()
        wrong["rounds"][0]["incumbent"] = "b"
        wrong["rounds"][1]["incumbent"] = "b"
        with self.assertRaises(ValueError):
            replay(wrong, data)
        wrong = frozen()
        wrong["rounds"][0]["selected"] = "invalid"
        with self.assertRaises(ValueError):
            replay(wrong, data)

    def test_null_diagnostic_is_optional_and_preassigned(self):
        paths = replay(frozen(), data)
        diagnostics = replay_null(paths, data, seed=123, draws=64)
        self.assertTrue(diagnostics["available"])
        self.assertEqual(diagnostics["round"], 1)
        self.assertEqual(diagnostics["source_policy"], "CERT-RSI")
        self.assertEqual(diagnostics["choice"], "b")
        self.assertEqual(diagnostics["rounds"], 3)
        json.dumps(diagnostics, allow_nan=False)
        no_edits = {"rounds": [batch(1, "base", "base", [])]}
        empty = replay(no_edits, data)
        self.assertFalse(
            replay_null(empty, lambda *_: self.fail("unexpected read"))["available"]
        )
