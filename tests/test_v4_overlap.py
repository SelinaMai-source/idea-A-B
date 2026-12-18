"""CPU-only checks for admission, ordering and failover to the original shell."""

import signal
import subprocess
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from ops import v4_overlap as runner


class OverlapTests(unittest.TestCase):
    def test_predecessors(self):
        self.assertEqual(runner.predecessor_stages("03", "05"), [])
        self.assertEqual(runner.predecessor_stages("03", "10"), ["05"])
        self.assertEqual(
            runner.predecessor_stages("14", "08"),
            ["03", "05", "10", "11", "12", "13", "15"],
        )
        for cpu, gpu in [("03", "08"), ("14", "11"), ("03", "summary")]:
            with self.assertRaises(ValueError):
                runner.predecessor_stages(cpu, gpu)

    def test_memory_and_disk_admission(self):
        def sample(gpu=24128, ram=36, disk=62):
            files = {
                "memory.max": str(62 * runner.GIB),
                "memory.current": str(60 * runner.GIB),
                "memory.stat": "file " + str((ram - 2) * runner.GIB),
                "meminfo": "MemAvailable: 100000000 kB",
            }
            with (
                patch.object(
                    runner.subprocess, "check_output", return_value=f"24564,{gpu}"
                ),
                patch.object(
                    runner.shutil,
                    "disk_usage",
                    return_value=SimpleNamespace(free=disk * runner.GIB),
                ),
                patch.object(Path, "read_text", lambda p: files[p.name]),
            ):
                return runner.resources()

        self.assertTrue(sample())
        self.assertFalse(sample(gpu=16000))
        self.assertFalse(sample(ram=16))
        self.assertFalse(sample(disk=10))

    def test_receipt_integrity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.multiple(runner.c, ROOT=root, BASE=root):
                self.assertFalse(runner.published("05"))
                runner.c.write(
                    root / "runs/05/published.json",
                    {"sha256": "old", "commit": "missing"},
                )
                runner.c.write(
                    root / runner.c.DIRS["05"] / "results/metrics_v4.json", {}
                )
                with self.assertRaisesRegex(RuntimeError, "drift"):
                    runner.published("05")

    def test_supervisor_recovers_after_failed_worker(self):
        # Only the private sleep process below can be signalled in this fixture.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logs").mkdir()
            script = runner.c.ROOT / "run_overlap_v4.sh"
            (root / script.name).write_text(script.read_text())
            (root / "env_v4.sh").write_text(
                'export V4="$PWD"\n'
                'python() { if [[ "$2" == probe ]]; then return 0; fi; '
                "[[ $(awk '{print $3}' /proc/\"$4\"/stat) == T ]] && echo parked; return 1; }\n"
                "sleep() { /bin/sleep 0.05; }\n"
            )
            owner = subprocess.Popen(["/bin/sleep", "30"])
            try:
                (root / "logs/queue.status").write_text(
                    f"pid={owner.pid} stage=03 attempt=1\n"
                )
                result = subprocess.run(
                    ["bash", script.name, "--worker"],
                    cwd=root,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=8,
                )
                self.assertEqual(result.returncode, 1, result)
                self.assertIn("parked", result.stdout)
                self.assertIn("stage=exit code=1", result.stdout)
                time.sleep(0.1)
                self.assertIsNone(owner.poll())
                self.assertNotEqual(
                    Path(f"/proc/{owner.pid}/stat").read_text().split()[2], "T"
                )
            finally:
                if owner.poll() is None:
                    owner.send_signal(signal.SIGCONT)
                    owner.terminate()
                owner.wait(timeout=3)
