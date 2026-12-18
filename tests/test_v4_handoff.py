"""Exercise the publication protocol using a private temporary Git remote."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from suite4 import core as c
from suite4 import handoff as h


class PublicationTests(TestCase):
    def test_offline_handoff(self):
        self.exercise_handoff(False)

    def test_pause_handoff(self):
        self.exercise_handoff(True)

    def exercise_handoff(self, paused):
        with TemporaryDirectory() as d:
            root = Path(d)
            prior = root / "v3"
            v3 = root / "workdir_v3"
            v4 = root / "workdir_v4"
            local = root / "bare"

            def run(*args, cwd=root):
                return subprocess.check_output(
                    [
                        "git",
                        "-c",
                        "user.name=Test",
                        "-c",
                        "user.email=test@example.invalid",
                        *args,
                    ],
                    cwd=cwd,
                    text=True,
                    stderr=subprocess.PIPE,
                ).strip()

            run("init", "--bare", str(local))
            run("init", "-b", "12.12_v3", str(v3))
            run("remote", "add", "origin", str(local), cwd=v3)
            run("commit", "--allow-empty", "-m", "Initial", cwd=v3)
            base = run("rev-parse", "HEAD", cwd=v3)
            run("worktree", "add", "-b", "12.12_v4", str(v4), base, cwd=v3)
            (v4 / "PROVENANCE_v4.md").write_text("Local only\n")
            run("add", ".", cwd=v4)
            run("commit", "-m", "Setup", cwd=v4)
            (prior / "logs").mkdir(parents=True)
            (prior / "queue.lock").touch()
            (prior / "logs/queue.status").write_text("stage=finished exit=0")
            for file in (
                "PROVENANCE_v3.md",
                "SUMMARY_REPORT_v3.md",
                "ICML2027_FINAL_SELECTION.md",
            ):
                if paused and file != "PROVENANCE_v3.md":
                    continue
                (v3 / file).write_text("Initial\n")
            for stage in ("03", "05", "10", "08"):
                if paused and stage == "08":
                    store = prior / "runs/08"
                    manifest = store / "paused-files.json"
                    trace = store / "key/step.steps"
                    c.write(trace, [1, 2])
                    c.write(manifest, {"step.steps": c.hashfile(trace)})
                    artifact = v3 / h.INTERIM
                    c.write(
                        artifact,
                        {
                            "stage": "08",
                            "version": "v3",
                            "key": "key",
                            "status": "paused",
                            "phase": "dev",
                            "test_locked": True,
                            "seed": 17,
                            "checkpoint": {
                                "path": "step.steps",
                                "actions": 2,
                                "replayed_exactly": True,
                                "sha256": c.hashfile(trace),
                                "local_manifest_sha256": c.hashfile(manifest),
                            },
                        },
                    )
                    run("add", ".", cwd=v3)
                    run("commit", "-m", "Pause", cwd=v3)
                    head = run("rev-parse", "HEAD", cwd=v3)
                    c.write(
                        store / "paused.json",
                        {"commit": head, "key": "key", "sha256": c.hashfile(artifact)},
                    )
                    (prior / "logs/queue.status").write_text(
                        f"stage=paused study=08 commit={head}"
                    )
                    break
                name = c.DIRS[stage]
                artifact = v3 / name / "results/metrics_v3.json"
                c.write(artifact, {"stage": stage})
                run("add", ".", cwd=v3)
                run("commit", "-m", "Receipt " + stage, cwd=v3)
                head = run("rev-parse", "HEAD", cwd=v3)
                c.write(
                    prior / "runs" / stage / "published.json",
                    {"commit": head, "metrics_sha256": c.hashfile(artifact)},
                )
            with patch.multiple(
                h, ROOT=v4, V3=v3, PRIOR=prior, BASE=root / "v4", ARCHIVE=base
            ):
                self.assertFalse(h.released())
                run("push", "origin", "12.12_v3", cwd=v3)
                self.assertTrue(h.released())
                if paused:
                    c.write(trace, [2, 1])
                    self.assertFalse(h.released())
                    c.write(trace, [1, 2])
                    freeze = trace.parent / "freeze.json"
                    freeze.touch()
                    self.assertFalse(h.released())
                    freeze.unlink()
                    self.assertFalse((prior / "runs/08/published.json").exists())
                artifact.write_text("changed")
                self.assertFalse(h.released())
                run("restore", ".", cwd=v3)
                with patch.object(h.time, "sleep", side_effect=AssertionError):
                    h.synchronize()
                self.assertEqual(c.read(root / "v4/sync.json")["v3"], head)
                self.assertTrue(h.confirmed("12.12_v4"))
                report = v4 / "REPORT.md"
                report.write_text("Verified\n")
                h.synchronize()
                sha = h.push([report], "Report")
                self.assertTrue(h.confirmed("12.12_v4"))
                self.assertEqual(run("rev-parse", "HEAD", cwd=v3), head)
                self.assertNotEqual(head, sha)
                self.assertEqual(h.push([report], "Retry"), sha)
                self.assertRaises(ValueError, h.push, [v4 / "unsafe.pt"], "Invalid")
