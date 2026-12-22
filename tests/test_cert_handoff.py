"""CPU-only handoff tests. No real children, model calls or GPU accesses."""

import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import Mock, patch


class HandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.script = Path(__file__).resolve().parents[1] / "run_math_pilot.sh"
        source = self.script.read_text().split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        self.agent = a = ModuleType("_math_watcher")
        with patch.dict(os.environ, CERT_HOME=str(self.root / "pilot"), LAB=str(self.root)):
            exec(compile(source, str(self.script), "exec"), vars(a))
        a.HOME.mkdir()
        a.smi = Mock(side_effect=lambda q: "24000" if q.startswith("gpu") else "")
        a.spawn = Mock(side_effect=AssertionError("no processes allowed"))

    def test_observes_acl_locks_across_trainer_gaps(self):
        a = self.agent
        for rel in ("v4/wait.lock", "v4/queue.lock", "acl_main/queue.lock"):
            lock = a.ACL / rel
            lock.parent.mkdir(exist_ok=True, parents=True)
            with lock.open("w") as owner:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertIn(rel, a.blocker())
                self.assertIn(rel, a.blocker(999))
        self.assertFalse(a.blocker())

    def test_gates_foreign_work_memory_and_unavailable_probe(self):
        a = self.agent
        a.smi = Mock(return_value="42\n")
        self.assertIn("42", a.blocker())
        self.assertFalse(a.blocker(42))
        a.smi = Mock(return_value="42\n65")
        self.assertIn("65", a.blocker(42))
        a.smi = Mock(side_effect=["", "12000"])
        self.assertIn("12000", a.blocker())
        a.smi = Mock(side_effect=OSError("probe failed"))
        self.assertIn("unavailable", a.blocker())

    def test_completion_requires_sentinel_and_zero_exit(self):
        a = self.agent
        for code, record, expected in [(0, False, "failed"), (1, True, "failed"), (0, True, "complete")]:
            if record:
                a.DONE.write_text('{"done":true}')
            daemon = Mock(pid=99)
            daemon.poll.return_value = None
            client = Mock(pid=100)
            client.poll.return_value = code
            a.spawn = Mock(side_effect=[daemon, client])
            self.assertEqual(a.run_pair()[0], expected)
            self.assertEqual(a.STOP.exists(), expected == "complete")
            daemon.terminate.assert_called_once()

    def test_idle_interval_resets_and_gpu_lock_is_exclusive(self):
        a = self.agent
        a.blocker = Mock(side_effect=["", "ACL", "", "", "", ""])
        a.time = Mock()
        a.time.monotonic.side_effect = [0, 91, 92, 182]

        def fake_pair():
            self.assertEqual(a.held([a.GPU]), a.GPU)
            self.assertEqual(a.held([a.QUEUE]), a.QUEUE)
            return "complete", ""

        a.run_pair = Mock(side_effect=fake_pair)
        a.sp = Mock()
        a.sp.check_output.return_value = "icml27_cert_rsi_fair"
        a.state = Mock()
        a.watch()
        a.run_pair.assert_called_once()
        self.assertEqual(a.time.monotonic.call_count, 4)
        self.assertIsNone(a.held([a.GPU, a.QUEUE]))

    def test_external_stop_and_completion_are_terminal(self):
        a = self.agent
        a.STOP.touch()
        a.watch()
        self.assertEqual(json.loads(a.STATUS.read_text())["phase"], "stopped")
        a.DONE.write_text('{"stage":"no-go"}')
        a.watch()
        self.assertEqual(json.loads(a.STATUS.read_text())["phase"], "complete")
        a.spawn.assert_not_called()
