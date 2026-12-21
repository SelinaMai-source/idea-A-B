"""Exercise scheduling in temporary stores without opening CUDA or any real task."""

import fcntl
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ops import v5_overlap as worker
from ops import v5_prepare
from suite5 import core, relay


class Parallel(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Path(temp.name) / "v5"
        self.store.mkdir()
        self.lock = self.store.parent / "v2/gpu.lock"
        self.lock.parent.mkdir()
        self.src = {"fixture": "test"}
        self.run = self.store / "runs/11" / core.source_id(self.src)
        self.enterContext(patch.object(relay, "STORE", self.store))
        self.enterContext(
            patch.multiple(worker, STORE=self.store, sources=lambda _: self.src)
        )
        self.enterContext(patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        self.panel = Mock(return_value={"blocked": ["fixture"]})
        self.enterContext(
            patch.dict(
                sys.modules, {"suite5.certify": SimpleNamespace(panel=self.panel)}
            )
        )

    def test_busy_gpu_no_preflight_or_import(self):
        with (
            self.lock.open("a") as f,
            patch.object(worker, "cpu_owner", return_value=12),
            patch.object(worker, "preflight", side_effect=AssertionError),
        ):
            fcntl.flock(f, fcntl.LOCK_EX)
            self.assertEqual(worker.main(), 75)
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        self.panel.assert_not_called()

    def test_no_cpu_window(self):
        for state in (
            "stage=11 waiting_for_gpu_lock",
            "stage=03 exit=1",
            "stage=05 device=gpu",
        ):
            relay.atomic(self.store / "logs/queue.status", state)
            self.assertEqual(worker.main(), 75)
        self.assertFalse(self.lock.exists())

    def test_check_cpu_window_twice(self):
        with (
            patch.object(worker, "cpu_owner", side_effect=[12, None]),
            patch.object(worker, "preflight"),
        ):
            self.assertEqual(worker.main(), 75)
        self.panel.assert_not_called()

    def test_dev_cache_reusable_by_supervisor(self):
        with (
            patch.object(worker, "cpu_owner", return_value=12),
            patch.object(worker, "preflight"),
        ):
            worker.main()
        self.assertEqual(self.panel.call_count, 1)
        self.assertEqual(self.panel.call_args.args[0].split, "dev")
        self.assertFalse((self.run / "freeze.json").exists())
        self.assertFalse((self.run.parent / "published.json").exists())
        data = core.process(
            core.config("11"), self.run, Mock(side_effect=AssertionError), self.src
        )
        self.assertTrue(data["test_locked"])
        self.assertEqual(data["failed"], ["fixture"])

    def test_pass_stays_dev_only(self):
        spec = core.config("11")
        self.panel.return_value = {
            "scores": {
                name: dict.fromkeys(spec["metrics"], 0.5) for name in core.methods(spec)
            },
            "active": dict.fromkeys(spec["mechanisms"], True),
        }
        with patch.object(worker, "cpu_owner", return_value=12):
            worker.preview(12)
        self.assertEqual(self.panel.call_count, 1)
        self.assertEqual(relay.read(self.run / "dev-0.json")["failed"], [])
        self.assertFalse((self.run / "freeze.json").exists())
        self.assertFalse(list(self.run.glob("test*")))

    def test_end_overlap_before_next_revision(self):
        self.panel.return_value = {"blocked": ["retry"], "retryable": True}
        with patch.object(worker, "cpu_owner", side_effect=[12, None]):
            worker.preview(12)
        self.assertEqual(self.panel.call_count, 1)
        self.assertFalse((self.run / "dev-1.json").exists())

    def test_freeze_and_source_drift(self):
        relay.write(self.run / "source.json", {"fixture": "other"})
        with self.assertRaisesRegex(RuntimeError, "source mismatch"):
            worker.preview(12)
        relay.write(self.run / "freeze.json", {})
        worker.preview(12)
        self.panel.assert_not_called()

    def test_prepare_only_dev_kitchens_and_resume(self):
        calls = []

        def clone(job, layout):
            self.assertEqual((job.stage, job.split, job.seed), ("11", "dev", 17))
            calls.append(layout)
            relay.atomic(
                job.run / "bc" / f"{layout}-{job.rng('partner', 0)}.pt", "fixture"
            )

        planner = SimpleNamespace(
            FIT_LAYOUTS=("a", "b"), CERT_LAYOUT="c", TRANSFER={"dev": "d", "test": "e"}
        )
        modules = {
            "suite4.worlds": SimpleNamespace(kitchen=clone),
            "11_CERT_RSI.planner_v5": planner,
        }
        with (
            patch.multiple(v5_prepare, STORE=self.store, sources=lambda _: self.src),
            patch.dict(sys.modules, modules),
        ):
            v5_prepare.partners()
            v5_prepare.partners()
        self.assertEqual(calls, list("abcd"))
        self.assertEqual(len(list((self.run / "bc").glob("*.pt"))), 4)
        self.assertFalse((self.run / "test").exists())

    def test_cpu_cache_install(self):
        stage, dest = self.store / "prep", self.store / "dest"
        pair = "dev/17/shared/pairs/dev/layout/2.json"
        model = "bc/layout-17.pt"
        files = [
            pair,
            model,
            "bc/layout-42.pt",
            "test/42/shared/pairs/test/layout/1.json",
            pair + ".partial",
            "dev-0.json",
        ]
        for file in files:
            relay.atomic(stage / file, "scratch")
        relay.atomic(dest / pair, "original")
        v5_prepare.install(stage, dest)
        self.assertEqual((dest / pair).read_text(), "original")
        self.assertEqual((dest / model).read_text(), "scratch")
        self.assertFalse(any((dest / f).exists() for f in files[2:]))
