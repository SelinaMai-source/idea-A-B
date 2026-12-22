"""Offline fixtures for the independent CPU MATH pilot data pipeline."""

import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cert_rsi import pilot_data as p


class PilotDataTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"CERT_HOME": str(self.home)}))
        self.fetch = self.enterContext(
            patch("urllib.request.urlopen", side_effect=AssertionError)
        )

    @staticmethod
    def fixtures(subject, split, *, download=False):
        if split == "train":
            assert subject in p.TRAIN
            rows = [
                {"problem": f"{subject} {i}", "solution": r"private \boxed{42}"}
                for i in range(1000)
            ]
            if subject == "algebra":
                rows.append({"problem": "algebra  1", "solution": r"\boxed{42}"})
            return rows
        assert split == "test" and subject in p.OOD
        return [
            {"problem": f"{subject} {i}", "solution": r"\boxed{2}", "level": f"Level {i}"}
            for i in range(1, 7)
        ]

    def test_train_isolation_and_manifest(self):
        with patch.object(p, "_records", side_effect=self.fixtures) as load:
            manifest = p.prepare()
            self.assertEqual(manifest["discarded_train"]["MATH/algebra/train/1000"],
                             "duplicate of MATH/algebra/train/1")
            self.assertEqual(manifest["train"], 2998)
            self.assertNotIn("private", p._manifest_path().read_text())
            self.assertEqual(manifest, p.prepare())
            seen = set()
            load.reset_mock()
            for seed in p.SEEDS:
                data = p.blocks(seed)
                self.assertEqual(p.blocks(seed, 2), data[:2])
                self.assertEqual(len(data), 10)
                for fit, cert in data:
                    self.assertEqual(fit, data[0][0])
                    self.assertEqual((len(fit), len(cert)), (64, 64))
                panel = data[0][0] + [r for _, cert in data for r in cert]
                keys = {p._key(t) for t in panel}
                self.assertEqual(len(keys), 704)
                self.assertFalse(seen.intersection(keys))
                seen.update(keys)
                data[0][0][0]["prompt"] = "changed"
                self.assertNotEqual(data[1][0][0]["prompt"], "changed")
            self.assertTrue(all(c.args[1] == "train" for c in load.call_args_list))
            self.assertEqual(len(seen), 2816)
            load.reset_mock()
            tasks = p.transfer()
            self.assertTrue(all(c.args[1] == "test" for c in load.call_args_list))
            self.assertEqual(
                [(t["subject"], t["level"]) for t in tasks],
                [(s, i) for s in p.OOD for i in (3, 4, 5)],
            )
            self.assertFalse(seen.intersection(map(p._key, tasks)))
            self.assertFalse((self.home / "runs").exists())
            self.fetch.assert_not_called()

    def test_refuse_overlap_and_duplicate_transfer(self):
        for collision in ("algebra  1", "geometry 4"):
            def records(subject, split, **kwargs):
                rows = self.fixtures(subject, split)
                if subject == "geometry":
                    rows[2]["problem"] = collision
                return rows

            with patch.object(p, "_records", side_effect=records):
                with self.assertRaisesRegex(ValueError, "overlap|Duplicate"):
                    p.prepare()
            self.assertFalse(p._manifest_path().exists())

    def test_manifest_drift(self):
        with patch.object(p, "_records", side_effect=self.fixtures):
            info = p.prepare()
            info["panels"]["17"]["fit_sha256"] = "changed"
            info["transfer_sha256"] = "changed"
            p._manifest_path().write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "manifest drift"):
                p.prepare()
            with self.assertRaisesRegex(ValueError, "panel order"):
                p.blocks(17)
            with self.assertRaisesRegex(ValueError, "panel order"):
                p.transfer()

    def test_invalid_run(self):
        for seed in (17.0, 18, True):
            with self.assertRaises(ValueError):
                p.blocks(seed)
        for n in (0, 11, True, 2.5):
            with self.assertRaises(ValueError):
                p.blocks(17, n)
        with patch.dict(os.environ, {"CERT_HOME": str(self.home / "cert_run")}):
            with self.assertRaisesRegex(ValueError, "separate"):
                p.prepare()

    def test_shard_validation_and_runtime_offline(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        buf = io.BytesIO()
        rows = [{"problem": "fixture", "solution": r"\boxed{5}",
                 "type": "Synthetic", "level": "Level 4"}]
        pq.write_table(pa.Table.from_pylist(rows), buf)
        raw = buf.getvalue()
        shard = ("Synthetic", 1, len(raw), hashlib.sha256(raw).hexdigest())
        with patch.dict(p.SHARDS, {("fixture", "test"): shard}):
            with self.assertRaises(FileNotFoundError):
                p._records("fixture", "test")
            self.fetch.assert_not_called()
            self.fetch.side_effect = [io.BytesIO(raw)]
            self.assertEqual(p._records("fixture", "test", download=True), rows)
            self.assertEqual(p._records("fixture", "test"), rows)
            self.fetch.assert_called_once()
            path = next(self.home.rglob("*.parquet"))
            path.write_bytes(b"X" + raw[1:])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                p._records("fixture", "test")
            self.fetch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
