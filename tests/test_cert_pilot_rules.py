"""No model calls. Frozen MATH replay and power-controller consistency."""

import json
import unittest
from collections import Counter

import numpy as np

from cert_rsi import pilot_rules as pilot
from cert_rsi import power_design as study


def frozen(*steps):
    base = "base"
    rounds = []
    for i in range(10):
        names, winner = steps[i] if i < len(steps) else ([], base)
        rounds.append({
            "round": i + 1,
            "incumbent": base,
            "candidates": [{"id": n, "valid": True} for n in names]
            + [{"id": "invalid", "valid": False}],
            "selected": winner,
        })
        base = winner
    return {
        "fit_tasks": [f"fit-{i}" for i in range(64)],
        "rounds": rounds,
        "final": base,
    }


def panel(part, passed=(), risk=(), tokens=1):
    return [
        {
            "task_id": f"{part}-{i}",
            "passed": i in passed,
            "risk": i in risk,
            "tokens": tokens,
            "answer": "private",
        }
        for i in range(64)
    ]


class PilotTests(unittest.TestCase):
    def test_skipped_fit_no_alpha_and_independent_paths(self):
        arc = frozen((["none"], "base"), (["a"], "a"), (["b"], "b"))
        counts = Counter()

        def fetch(ident, part):
            self.assertNotIn(part, ("ood", "transfer"))
            self.assertNotEqual(ident, "invalid")
            counts[ident, part] += 1
            if part == "fit":
                n = {"base": 0, "none": 0, "a": 4, "b": 11}[ident]
            else:
                n = {"base": 0, "a": 4, "b": 11}[ident]
            return panel(part, range(n), tokens=n + 1)

        out = pilot.replay(arc, fetch)
        self.assertEqual(tuple(out), pilot.PATHS)
        self.assertEqual(max(counts.values()), 1)
        self.assertNotIn("private", json.dumps(out, allow_nan=False))
        for path in out.values():
            self.assertEqual(len(path), 10)
            self.assertIsNone(path[0]["alpha"])
            self.assertIsNone(path[0]["choice"])
            parts = [part for r in path for part in r["cert_blocks"]]
            self.assertEqual(parts, [f"cert-{i}" for i in range(len(parts))])
        self.assertTrue(all(r["cert_tokens"] == 0 for r in out["Original"]))
        self.assertEqual(out["Naive Holdout"][2]["cert_blocks"], ["cert-1"])
        self.assertEqual(out["Bonferroni"][2]["incumbent"], "base")
        first, second = out["CERT-RSI"][1:3]
        self.assertEqual(first["cert_count"], 128)
        self.assertEqual(first["cert_tokens"], 128 * 6)
        self.assertEqual(first["threshold"], 40)
        self.assertEqual(first["first_crossing"], 67)
        self.assertEqual(first["fit_gain"], 4 / 64)
        self.assertEqual(second["incumbent"], "a")
        self.assertEqual(second["cert_blocks"], ["cert-2"])
        self.assertEqual(second["threshold"], 50)
        self.assertEqual(second["first_crossing"], 11)  # Four leading ties.
        self.assertEqual(second["selected"], "b")
        self.assertEqual(len(out["SignLOND192"][1]["looks"]), 1)
        self.assertEqual(out["SignLOND192"][2]["cert_count"], 192)

    def test_futility_rejection_memory_and_fit_ablation(self):
        arc = frozen((["noisy"], "noisy"), (["noisy", "a"], "noisy"),
                     (["a", "b"], "b"))

        def fetch(ident, part):
            if part == "fit":
                return panel(part, {"base": [0], "noisy": [1, 2], "a": [0, 1],
                                    "b": [0, 1, 2]}[ident])
            return panel(part, range(8) if ident == "b" else ())

        out = pilot.replay(arc, fetch)
        self.assertIsNone(out["CERT-RSI"][0]["choice"])
        self.assertEqual(out["No-CSCV"][0]["choice"], "noisy")
        self.assertEqual(out["No-CSCV"][1]["excluded_rejections"], ["noisy"])
        rejected = out["CERT-RSI"][1]
        self.assertFalse(rejected["accepted"])
        self.assertEqual(rejected["cert_blocks"], ["cert-0"])
        self.assertEqual(rejected["reason"], "nonpositive certification gain")
        last = out["CERT-RSI"][2]
        self.assertEqual(last["excluded_rejections"], ["a"])
        self.assertEqual(last["cert_blocks"], ["cert-1"])
        self.assertEqual(last["threshold"], 100)

    def test_record_prefix_even_if_evidence_falls_and_risk_delays(self):
        def fetch(ident, part):
            if part == "fit":
                return panel(part, range(8) if ident == "a" else ())
            if part == "cert-0":
                if ident == "a":
                    return panel(part, range(7), risk=[15])
                return panel(part, range(7, 12))
            return panel(part)

        out = pilot.replay(frozen((["a"], "a")), fetch)
        full = out["CERT-RSI"][0]
        self.assertTrue(full["accepted"])
        self.assertEqual(full["first_crossing"], 7)
        self.assertEqual(full["cert_count"], 128)
        self.assertFalse(full["looks"][0]["risk_ok"])
        self.assertTrue(full["looks"][1]["risk_ok"])
        self.assertLessEqual(full["risk_upper"], 0.10)
        self.assertTrue(out["No-EValue"][0]["accepted"])
        self.assertFalse(out["Bonferroni"][0]["accepted"])

    def test_no_budget_reuse_and_fixed_tests_require_full_allocation(self):
        def fetch(ident, part):
            return panel(part, range(int(ident)) if part == "fit" and ident != "base"
                         else range(1) if ident != "base" else ())

        arc = frozen(*[([str(i)], str(i)) for i in range(1, 11)])
        paths = pilot.replay(arc, fetch)
        self.assertEqual([r["cert_count"] for r in paths["CERT-RSI"]],
                         [192, 192, 192, 64] + [0] * 6)
        self.assertEqual([r["cert_count"] for r in paths["SignLOND192"]],
                         [192, 192, 192] + [0] * 7)
        for name in ("Bonferroni192", "SignLOND192", "CERT-RSI"):
            self.assertIsNone(paths[name][-1]["alpha"])
            self.assertEqual(paths[name][-1]["reason"], "insufficient fresh blocks")
            self.assertLessEqual(sum(r["cert_count"] for r in paths[name]), 640)

    def test_invalid_manifests_and_blocks(self):
        arc = frozen((["a"], "a"))
        for mode in ("short", "missing", "repeat", "swap", "reuse"):
            def fetch(ident, part, mode=mode):
                rows = panel(part, range(7) if ident == "a" else ())
                if part == "cert-0" and ident == "a":
                    if mode == "short":
                        return rows[:-1]
                    if mode == "missing":
                        del rows[3]["task_id"]
                    if mode == "repeat":
                        rows[1]["task_id"] = rows[0]["task_id"]
                    if mode == "swap":
                        rows.reverse()
                    if mode == "reuse":
                        rows[1]["task_id"] = "fit-0"
                return rows

            with self.assertRaises(ValueError, msg=mode):
                pilot.replay(arc, fetch)
        arc["rounds"][0]["selected"] = "invalid"
        with self.assertRaises(ValueError):
            pilot.replay(arc, fetch)

    def test_live_decisions_match_simulation_with_same_blocks(self):
        rng = np.random.default_rng(458)
        for _ in range(20):
            delta = rng.choice([-1, 0, 1], 192, p=[.06, .78, .16])
            harm = (rng.random(192) < .018) & (delta == 0)
            w, l = (delta > 0).cumsum(), (delta < 0).cumsum()
            rank, sign, _, _ = study.tables()
            data = tuple(v[None, 63::64] for v in (
                np.maximum.accumulate(rank[w, l]), sign[w, l], w > l, harm.cumsum(),
            ))
            tested = int(rng.integers(0, 6))
            deployed = int(rng.integers(0, tested + 1))
            used = 0 if tested == 0 else int(rng.integers(tested, min(3 * tested, 10) + 1))

            class Panels:
                @staticmethod
                def read(ident, part):
                    block = int(part[5:]) - used
                    sl = slice(64 * block, 64 * (block + 1))
                    if ident == "base":
                        return panel(part, np.flatnonzero(delta[sl] < 0))
                    return panel(part, np.flatnonzero(delta[sl] > 0), np.flatnonzero(harm[sl]))

            for name in ("CERT-RSI", "Bonferroni", "Bonferroni192", "SignLOND192"):
                plan = pilot._TEST[name]
                state = pilot._State("base", used=used, tested=tested, deployments=deployed)
                scores = {"base": np.zeros(64), "a": np.ones(64)}
                entry = pilot._entry(name, state, {"round": tested + 1}, scores)
                pilot._test(name, state, entry, Panels())
                _, ok, blocks = study.decide(
                    plan, data, np.array([tested]), np.array([deployed]), np.array([10 - used])
                )
                self.assertEqual(entry["accepted"], bool(ok[0]))
                self.assertEqual(entry["cert_count"], int(blocks[0]) * 64)
