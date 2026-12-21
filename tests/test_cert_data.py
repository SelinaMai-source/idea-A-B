"""Pure metadata checks for the locked code tasks. Never execute benchmark code."""

import ast
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cert_rsi import data


class DataContract(unittest.TestCase):
    def test_helper_is_not_the_entry_point(self):
        row = {
            "task_id": 700,
            "code": "def helper(a): return 12345\ndef answer(v, *, option=False): return helper(v)",
            "text": "Compute the result.",
            "test_setup_code": "",
            "test_list": ["assert answer(4) == 12345"],
            "challenge_test_list": ["assert answer(5) == 12345"],
        }
        item, _ = data._mbpp(row)
        self.assertEqual(item["entry_point"], "answer")
        self.assertIn("def answer(v, *, option=False):", item["prompt"])
        self.assertNotIn("12345", item["prompt"])
        self.assertNotIn("helper", item["prompt"])
        self.assertNotIn("answer(5)", item["tests"])
        self.assertIn("answer(5)", data._mbpp(row, True)[0]["tests"])

    def test_checksum_drift_rejected_before_parse(self):
        with tempfile.TemporaryDirectory() as d, patch.object(data, "DATA", Path(d)):
            (Path(d) / data.MBPP).write_bytes(b"untrusted")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                data.load_mbpp()

    def test_checked_download_and_offline_reuse(self):
        payload = b"official bytes"
        fake = {
            "example": {
                "sha256": hashlib.sha256(payload).hexdigest(),
                "url": "https://example.invalid/",
            }
        }
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(data, "DATA", Path(d)),
            patch.object(data, "SOURCES", fake),
            patch.object(data.urllib.request, "urlopen") as request,
        ):
            request.return_value.__enter__.return_value.read.return_value = payload
            data.cache()
            data.cache()
            self.assertEqual(request.call_count, 1)
            self.assertEqual((Path(d) / "example").read_bytes(), payload)


@unittest.skipUnless(
    all((data.DATA / n).exists() for n in data.SOURCES),
    "cache official data via python -m cert_rsi.data",
)
class OfficialData(unittest.TestCase):
    def test_official_humaneval_prompts_and_invoke(self):
        raw = data._records(data.HUMANEVAL)
        items = data.load_humaneval()
        self.assertEqual(len(items), 164)
        for source, r in zip(raw, items, strict=True):
            self.assertEqual(set(r), {"id", "entry_point", "tests", "prompt"})
            self.assertEqual(r["prompt"], source["prompt"])
            self.assertEqual(
                r["tests"], source["test"] + f"\n\ncheck({r['entry_point']})\n"
            )
            self.assertNotIn("canonical_solution", r)

    def test_mbpp_official_split_and_signature(self):
        records = data.load_mbpp("all")
        self.assertEqual(len(records), 964)
        self.assertEqual(len(data.load_mbpp()), 374)
        self.assertEqual(len(data.load_mbpp("validation")), 90)
        self.assertEqual(len(data.load_mbpp("test")), 500)
        raw = {f"MBPP/{r['task_id']}": r for r in data._records(data.MBPP)}
        for r in records:
            self.assertEqual(set(r), {"id", "entry_point", "tests", "prompt"})
            self.assertIn(f"def {r['entry_point']}(", r["prompt"])
            source = raw[r["id"]]
            self.assertIn(source["text"].strip(), r["prompt"])
            self.assertNotIn("assert ", r["prompt"])
            self.assertEqual(
                r["tests"].strip(),
                "\n".join([source["test_setup_code"], *source["test_list"]]).strip(),
            )
            self.assertTrue(
                all(case not in r["prompt"] for case in source["test_list"])
            )
            self.assertEqual(
                sum(isinstance(n, ast.Assert) for n in data._parse(r["tests"]).body), 3
            )

    def test_isolated_fit_shards(self):
        for seed in data.FIT_SEEDS:
            expected = data.split_mbpp(seed, 10)[0][0]
            scope = data._fit_path(seed)
            with patch.object(
                data, "_records", side_effect=AssertionError("read private task files")
            ):
                self.assertEqual(data.load_fit(seed), expected)
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.object(data, "DATA", Path(tmp)),
            ):
                target = data._fit_path(seed)
                target.parent.mkdir(parents=True)
                target.write_bytes(scope.read_bytes() + b" ")
                with self.assertRaisesRegex(ValueError, "digest"):
                    data.load_fit(seed)
        with self.assertRaises(ValueError):
            data.load_fit(-1)

    def test_fixed_fit_fresh_blocks_and_prefix(self):
        seed = 17
        plan = data.split_mbpp(seed, 10)
        self.assertEqual(plan[:3], data.split_mbpp(seed, 3))
        self.assertNotEqual(plan[0], data.split_mbpp(42, 1)[0])
        fit_ids = [r["id"] for r in plan[0][0]]
        self.assertEqual(len(set(fit_ids)), 24)
        self.assertTrue(all(601 <= int(i.split("/")[1]) <= 974 for i in fit_ids))
        selected = list(fit_ids)
        for fit, cert in plan:
            self.assertEqual([r["id"] for r in fit], fit_ids)
            self.assertEqual(len(cert), 64)
            selected.extend(r["id"] for r in cert)
        self.assertEqual(len(set(selected)), 664)
        raw = {f"MBPP/{r['task_id']}": r for r in data._records(data.MBPP)}
        hashes = [data._mbpp(raw[i])[1] for i in selected]
        for field in zip(*hashes, strict=True):
            self.assertEqual(len(set(field)), 664)
        for n in (0, 11):
            with self.assertRaises(ValueError):
                data.split_mbpp(seed, n)
