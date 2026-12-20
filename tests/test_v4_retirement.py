"""The original supervisor remains live. Test the successor entry point offline."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from suite4 import core, publish


class Retirement(TestCase):
    def test_unchanged_fingerprint_and_queue(self):
        self.assertTrue(Path(publish.__file__).name == "__init__.py")
        self.assertIn("08", core.DIRS)
        self.assertEqual(list(publish._reports.DIRS), list(core.DIRS)[:-1])
        self.assertEqual(list(publish._reports.DIRS)[-1], "15")
        self.assertTrue(callable(publish.reports))
        with patch.object(publish._reports, "publish") as run:
            publish.publish("15")
            run.assert_called_once_with("15")

    def test_skip_verify_and_summary(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "08_DR_CR/results/skipped_v4.json"
            item = {"sha256": "abc", "commit": "def"}
            core.write(root / "runs/15/published.json", item)
            (root / "PROVENANCE_v4.md").write_text("# History\n")
            with (
                patch.multiple(publish, ROOT=root, BASE=root, SKIP=target),
                patch.object(publish, "require") as require,
                patch.object(publish, "git", return_value="blob"),
                patch.object(publish, "hashfile", return_value="abc"),
                patch.object(publish, "push") as push,
                patch.object(publish._reports, "publish") as run,
                patch.object(publish._reports, "summary") as summary,
            ):
                publish.publish("08")
                push.assert_called_once()
                self.assertEqual(core.read(target)["status"], "skipped")
                self.assertEqual(core.read(target)["next"], ["03", "11", "05", "10"])
                self.assertIn(
                    "03 → 11 → 05 → 10", (root / "PROVENANCE_v4.md").read_text()
                )
                self.assertFalse((root / "runs/08").exists())
                publish.publish("summary")
                summary.assert_called_once()
                core.write(target, {"status": "unknown"})
                with self.assertRaises(ValueError):
                    publish.publish("summary")
                with (
                    patch.object(publish, "hashfile", return_value="changed"),
                    self.assertRaises(ValueError),
                ):
                    publish.publish("08")
                require.assert_called_with("08")
                run.assert_not_called()
