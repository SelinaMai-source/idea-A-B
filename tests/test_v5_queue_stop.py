"""Exercise the parallel worker in a temporary tree with only the local plan available."""

import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Each shell call records the effective device and probes an independent open
# file description. A shared probe succeeds unless the supervisor owns an
# exclusive lock. Only the static relay plan is executed by a Python process.
ENV = r"""
export CUDA_VISIBLE_DEVICES="" V5="$PWD/../v5" LAB="$PWD/../v2"
git() {
    [[ "$*" == "branch --show-current" ]] || exit 90
    echo 12.12_v5
}
sleep() { echo "$1" >>"$V5/backoff"; }
python() {
    [[ $# == 3 && $1 == -m ]] || exit 91
    [[ /proc/$$/fd/7 -ef "$V5/queue.lock" ]] || exit 92
    if flock -sn "$V5/queue.lock" true; then exit 93; fi
    local lock=free
    if ! flock -sn "$LAB/gpu.lock" true; then
        if [[ /proc/$$/fd/8 -ef "$LAB/gpu.lock" ]]; then
            lock=held
        else
            lock=external
        fi
    fi
    echo "$2 $3 ${CUDA_VISIBLE_DEVICES:-cpu} $lock" >>"$V5/seen"
    case "$2 $3" in
        "suite5.relay plan") "$TEST_PYTHON" -BS -m suite5.relay plan; return ;;
        "suite5.relay wait") return 0 ;;
        "suite5.relay "*|"ops.v5_rev0 "*) [[ $V5_SUPERVISOR == $$ ]] || exit 95 ;;
        *) exit 96 ;;
    esac
    if [[ "$2 $3" == "$FAIL_CALL" ]]; then
        if [[ $PERSIST == yes || ! -f $V5/failed ]]; then
            : >"$V5/failed"
            return 1
        fi
    fi
    return 0
}
"""


class QueueStop(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.work = base / "workdir_v5"
        self.store = base / "v5"
        self.lab = base / "v2"
        (self.store / "logs").mkdir(parents=True)
        self.lab.mkdir()
        (self.work / "suite5").mkdir(parents=True)
        (self.work / "suite5/__init__.py").touch()
        for name in ("run_v5_parallel.sh", "suite5/relay.py"):
            shutil.copyfile(ROOT / name, self.work / name)
        (self.work / "env_v5.sh").write_text(ENV)
        # No model entry points, network clients or GPU utilities in this PATH.
        tools = base / "bin"
        tools.mkdir()
        for name in ("bash", "dirname", "flock", "true", "tee", "date", "mv", "cat"):
            (tools / name).symlink_to(shutil.which(name, path=os.defpath))
        self.env = {
            "PATH": str(tools),
            "HOME": str(base),
            "CUDA_VISIBLE_DEVICES": "",
            "TEST_PYTHON": sys.executable,
        }
        self.trace = self.store / "seen"
        self.status = self.store / "logs/queue.status"

    def worker(self, fail="", persistent=False):
        result = subprocess.run(
            ["bash", "run_v5_parallel.sh", "--worker"],
            cwd=self.work,
            check=False,
            env={
                **self.env,
                "FAIL_CALL": fail,
                "PERSIST": "yes" if persistent else "no",
            },
            capture_output=True,
            text=True,
            timeout=10,
        )
        if persistent:
            self.assertNotEqual(result.returncode, 0, result.stdout)
        else:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return self.trace.read_text().splitlines() if self.trace.exists() else []

    @staticmethod
    def schedule():
        commands = ["suite5.relay plan cpu free", "suite5.relay wait cpu free"]
        for stage in ("03", "11", "05", "10", "summary"):
            device, lock = (
                ("cpu", "free") if stage in ("03", "summary") else ("0", "held")
            )
            commands.extend(
                [
                    f"suite5.relay {stage} cpu {lock}",
                    f"ops.v5_rev0 {stage} {device} {lock}",
                ]
            )
        return commands

    def test_order_and_exclusive_device_lock(self):
        self.assertEqual(self.worker(), self.schedule())
        self.assertIn("stage=finished exit=0", self.status.read_text())

    def test_existing_supervisor_keeps_exclusive_queue(self):
        self.status.write_text("existing owner")
        with (self.store / "queue.lock").open("a") as queue:
            fcntl.flock(queue, fcntl.LOCK_EX)
            self.assertEqual(self.worker(), [])
        self.assertEqual(self.status.read_text(), "existing owner")
        self.assertFalse((self.lab / "gpu.lock").exists())

    def test_11_waits_for_external_lock_and_then_takes_over(self):
        expected = self.schedule()
        expected[:4] = [row.replace("free", "external") for row in expected[:4]]
        with ThreadPoolExecutor(max_workers=1) as pool:
            with (self.lab / "gpu.lock").open("a") as owner:
                fcntl.flock(owner, fcntl.LOCK_EX)
                worker = pool.submit(self.worker)
                deadline = time.monotonic() + 5
                while not worker.done() and time.monotonic() < deadline:
                    if (
                        self.status.exists()
                        and "stage=11 waiting_for_gpu_lock" in self.status.read_text()
                    ):
                        break
                    time.sleep(0.01)
                else:
                    self.fail("worker did not wait for the temporary GPU lock")
                self.assertEqual(self.trace.read_text().splitlines(), expected[:4])
            self.assertEqual(worker.result(timeout=10), expected)

    def test_worker_retry_rechecks_11_before_05(self):
        expected = self.schedule()
        index = expected.index("suite5.relay 11 cpu held")
        expected[index:index] = expected[index : index + 2]
        self.assertEqual(self.worker("ops.v5_rev0 11"), expected)
        self.assertEqual((self.store / "backoff").read_text().splitlines(), ["60"])
        self.assertIn("stage=finished exit=0", self.status.read_text())

    def test_exhausted_preflight_stops_before_stage_worker(self):
        expected = self.schedule()
        failed = "suite5.relay 11 cpu held"
        self.assertEqual(
            self.worker("suite5.relay 11", persistent=True),
            expected[: expected.index(failed)] + [failed] * 5,
        )
        self.assertRegex(self.status.read_text(), r"stage=11 exit=[1-9]")
        self.assertEqual(
            (self.store / "backoff").read_text().splitlines(),
            ["60", "120", "180", "240"],
        )
        for path in (self.store / "queue.lock", self.lab / "gpu.lock"):
            with path.open("a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
