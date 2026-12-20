"""The handoff is exercised only against isolated, local Git repositories."""

import fcntl
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from suite5 import core, publish, relay


class Relay(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        base = Path(t.name)
        self.v4 = base / "workdir_v4"
        self.v5 = base / "workdir_v5"
        self.prior = base / "v4"
        self.store = base / "v5"
        self.origin = base / "remote.git"
        self.status = self.prior / "logs/queue.status"
        relay.atomic(self.status, "pid=1 stage=12 exit=1")
        self.v4.mkdir()
        self.store.mkdir()
        self.g("init", "--quiet", "--bare", str(self.origin))
        self.g("init", "--quiet", "-b", "12.12_v4")
        self.g("remote", "add", "origin", str(self.origin))
        self.g("config", "user.name", "Local")
        self.g("config", "user.email", "test@localhost")
        self.g("config", "commit.gpgsign", "false")
        for name in relay.PREVIOUS.values():
            relay.write(self.v4 / name / "results/metrics_v4.json", {"fixture": name})
        for name in relay.SUMMARY:
            relay.atomic(self.v4 / name, "fixture\n")
        self.g("add", ".")
        self.g("commit", "-qm", "fixture")
        self.head = self.g("rev-parse", "HEAD")
        measured = self.head
        rel = self.v4 / relay.PREVIOUS["15"] / "results/metrics_v4.json"
        relay.write(
            self.v4 / relay.SKIP,
            {
                "stage": "08",
                "version": "v4",
                "status": "skipped",
                "test_locked": True,
                "after": "15",
                "after_sha256": relay.sha(rel),
                "after_commit": measured,
                "next_branch": relay.REF,
                "next": list(relay.ORDER),
                "retired": ["12", "13", "14"],
            },
        )
        self.g("add", relay.SKIP)
        self.g("commit", "-qm", "skip 08")
        self.head = self.g("rev-parse", "HEAD")
        self.g("worktree", "add", "-q", "-b", relay.REF, str(self.v5))
        self.g("push", "-q", "origin", "12.12_v4")
        for k, name in relay.PREVIOUS.items():
            relay.write(
                self.prior / "runs" / k / "published.json",
                {
                    "commit": measured,
                    "sha256": relay.sha(self.v4 / name / "results/metrics_v4.json"),
                },
            )
        p = patch.multiple(
            relay,
            ROOT=self.v5,
            STORE=self.store,
            V4=self.v4,
            PRIOR=self.prior,
            BASELINE=self.head,
        )
        p.start()
        self.addCleanup(p.stop)

    def g(self, *args):
        return relay.git(*args, cwd=self.v4)

    def test_error_exit_does_not_touch_locks_or_gpu(self):
        with patch.object(relay, "git", side_effect=AssertionError):
            self.assertIsNone(relay.prior_head())
        self.assertFalse((self.store.parent / "v2/gpu.lock").exists())
        self.assertFalse((self.prior / "queue.lock").exists())
        self.assertFalse((self.store / "release.json").exists())

    def test_verify_all_and_wait_for_unlock(self):
        relay.atomic(self.status, "stage=finished exit=0")
        with (self.prior / "queue.lock").open("w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                relay.prior_head()
        self.assertEqual(relay.prior_head(), self.head)
        with patch.object(relay, "remote", return_value="different"):
            self.assertIsNone(relay.prior_head())
        relay.wait()
        self.assertEqual(relay.read(self.store / "release.json")["v4"], self.head)
        skip = self.v4 / relay.SKIP
        saved = relay.read(skip)
        for key, value in [
            ("status", "interrupted"),
            ("after_commit", "wrong"),
            ("next", ["03", "10", "11", "05"]),
            ("test_locked", False),
        ]:
            relay.write(skip, {**saved, key: value})
            self.assertIsNone(relay.prior_head())
        skip.unlink()
        self.assertIsNone(relay.prior_head())
        relay.write(skip, saved)
        (self.v4 / relay.PREVIOUS["15"] / "results/metrics_v4.json").write_text("{}")
        self.assertIsNone(relay.prior_head())

    def test_live_process_guard_requires_release_locks_and_order(self):
        relay.atomic(self.status, "stage=finished exit=0")
        (self.prior / "queue.lock").touch()
        relay.wait()
        (self.store.parent / "v2").mkdir()
        # A separate supervisor owns both locks. Neither path points into a live queue.
        script = """
from suite5 import core, publish, relay
from pathlib import Path
import sys
base=Path.cwd().parent
relay.ROOT=Path.cwd()
relay.V4=base/'workdir_v4'
relay.PRIOR=base/'v4'
relay.STORE=base/'v5'
relay.BASELINE=sys.argv[1]
relay.guard("03")
try:
    relay.guard("11")
except FileNotFoundError as err:
    assert Path(err.filename).parent.name=="03"
else:
    raise AssertionError("missing 03 receipt")
from unittest.mock import patch
with patch.object(relay,"receipt") as prior:
    for study, others in [("11",["03"]),("05",["03","11"]),("10",["03","11","05"])]:
        prior.reset_mock()
        relay.guard(study)
        assert [c.args[0] for c in prior.call_args_list]==others
        assert all(c.kwargs["required"] for c in prior.call_args_list)
"""
        cmd = 'exec 7>>../v5/queue.lock 8>>../v2/gpu.lock; flock 7; flock 8; export V5_SUPERVISOR=$$; "$1" -c "$2" "$3"; exit $?'
        env = dict(
            os.environ,
            PYTHONPATH=str(Path(__file__).resolve().parents[1])
            + os.pathsep
            + os.getenv("PYTHONPATH", ""),
        )
        subprocess.run(
            ["bash", "-ec", cmd, "local", sys.executable, script, self.head],
            check=True,
            cwd=self.v5,
            env=env,
            timeout=20,
        )

    def test_scoped_idempotent_publication(self):
        other = self.v5 / "untouched.txt"
        relay.atomic(other, "leave staged\n")
        relay.git("add", "untouched.txt")
        with self.assertRaises(ValueError):
            relay.push([other], "invalid")
        files = [
            self.v5 / relay.ORDER["03"] / r
            for r in ["REPORT_v5.md", "results/metrics_v5.json"]
        ]
        for f in files:
            relay.atomic(f, "{}\n")
        head = relay.push(files, "fixture only")
        self.assertEqual(relay.remote("12.12_v4"), self.head)
        self.assertEqual(relay.git("diff", "--cached", "--name-only"), other.name)
        self.assertEqual(head, relay.push(files, "no changes"))
        relay.write(
            self.store / "runs/03/published.json",
            {
                "commit": head,
                "files": {str(f.relative_to(self.v5)): relay.sha(f) for f in files},
            },
        )
        self.assertEqual(relay.receipt("03")["commit"], head)
        files[0].write_text("tamper")
        with self.assertRaises(ValueError):
            relay.receipt("03")

    def test_four_scoped_reports_and_final_aggregate(self):

        src = {"temporary": "synthetic"}
        provenance = self.v5 / "PROVENANCE_v5.md"
        relay.atomic(provenance, "# Temporary exercise\n")
        relay.write(self.store / "release.json", {"v4": self.head})
        calls = []

        def execute(k):
            calls.append(k)
            path = self.store / "runs" / k / core.source_id(src)

            def panel(job):
                if k == "10":
                    return {
                        "blocked": ["temporary prerequisite failure"],
                        "details": {
                            "validation": {
                                "refusal_validation": {
                                    "flip_rate": 0,
                                    "balanced_accuracy": 0.95,
                                },
                                "armo_accuracy": {"attribute": 0.74},
                            }
                        },
                    }
                s = job.spec
                return {
                    "scores": {
                        name: {metric: 0.0 for metric in s["metrics"]}
                        for name in core.methods(s)
                    },
                    "details": {},
                    "active": dict.fromkeys(s["mechanisms"], True),
                    "constraints": ["temporary negative result"],
                }

            return core.process(core.config(k), path, panel, src)

        with (
            patch.multiple(
                publish,
                ROOT=self.v5,
                STORE=self.store,
                PROVENANCE=provenance,
                execute=execute,
                guard=lambda k: None,
            ),
            patch.multiple(core, STORE=self.store, sources=lambda k: src),
        ):
            for stage in relay.ORDER:
                publish.publish(stage)
                self.assertEqual(
                    relay.receipt(stage)["commit"], relay.remote(relay.REF)
                )
            publish.publish("summary")
            last = relay.remote(relay.REF)
            self.assertEqual(relay.read(self.store / "summary.json")["commit"], last)
            for stage in relay.ORDER:
                publish.publish(stage)
            self.assertEqual(calls, list(relay.ORDER))
            self.assertEqual(
                {f.stem for f in (self.store / "review").glob("*.md")}, {"03", "10"}
            )
            for stage in ("03", "10"):
                body = (self.store / "review" / (stage + ".md")).read_text()
                self.assertIn(relay.receipt(stage)["commit"], body)
                self.assertIn("Test locked", body)
            self.assertEqual(relay.remote("12.12_v4"), self.head)
            self.assertEqual(
                relay.git("rev-list", "--count", self.head + "..HEAD"), "5"
            )
            self.assertEqual(
                (self.v5 / "ICML2027_V5_VERDICT.md").read_text().count("Test locked"), 4
            )

    def test_shell_schedule_and_device_lock(self):
        # Use the checked-in supervisor and real plan with temporary locks and
        # shell stubs for every worker. No model, network or GPU is needed.
        root = Path(__file__).resolve().parents[1]
        (self.store / "logs").mkdir()
        (self.store.parent / "v2").mkdir()
        (self.v5 / "run_v5.sh").write_bytes((root / "run_v5.sh").read_bytes())
        (self.v5 / "env_v5.sh").write_text("""
export CUDA_VISIBLE_DEVICES="" V5="$PWD/../v5" LAB="$PWD/../v2"
function python() {
    if [[ $2 == suite5.relay && $3 == plan ]]; then
        "$TEST_PYTHON" -m suite5.relay plan
        return
    fi
    local lock=free
    if ! flock -n "$LAB/gpu.lock" true; then lock=held; fi
    echo "$2 $3 ${CUDA_VISIBLE_DEVICES:-cpu} $lock" >> "$V5/seen"
}
""")
        env = dict(os.environ, TEST_PYTHON=sys.executable, PYTHONPATH=str(root))
        subprocess.run(
            ["bash", "run_v5.sh", "--worker"],
            cwd=self.v5,
            check=True,
            env=env,
            timeout=15,
        )
        expected = ["suite5.relay wait cpu free"]
        for k in ["03", "11", "05", "10", "summary"]:
            device, lock = ("cpu", "free") if k in ("03", "summary") else ("0", "held")
            expected.extend(
                [f"suite5.relay {k} cpu {lock}", f"suite5.publish {k} {device} {lock}"]
            )
        self.assertEqual((self.store / "seen").read_text().splitlines(), expected)
        self.assertIn(
            "stage=finished exit=0", (self.store / "logs/queue.status").read_text()
        )
