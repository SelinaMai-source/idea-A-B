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
                (v3 / file).write_text("Initial\n")
            for stage, name in list(c.DIRS.items())[:4]:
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
