"""Offline replay of the real planner and publication path with a synthetic environment."""

import tempfile
import unittest
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ops import v5_rev0 as stop
from suite5 import core, publish, relay

planner = import_module("11_CERT_RSI.planner_v5")


def observations(_a, _j, programs, games, phase, _k, _skill):
    # Kitchen fit advantage coupled to an ALFWorld risk increase.
    a = np.zeros((len(programs), len(games), 2, 2))
    if phase == "transfer":
        a[:, 0, 0, 0] = 1
        a[0, :, 1, 1] = 1
    else:
        a[1, :, 1, 0] = 1
        a[1, :, 0, 1] = 1
    return a


class RevisionStop(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        root = tmp / "repo"
        root.mkdir()
        self.enterContext(
            patch.multiple(
                relay, ROOT=root, STORE=tmp / "store", guard=Mock(), branch=Mock()
            )
        )
        self.enterContext(
            patch.object(publish, "PROVENANCE", root / "PROVENANCE_v5.md")
        )
        self.enterContext(patch.object(publish, "ROOT", root))
        publish.PROVENANCE.write_text("# Fixture\n")
        relay.git("init", "--quiet", "-b", "12.12_v5")
        relay.git("init", "--quiet", "--bare", str(tmp / "remote"))
        relay.git("remote", "add", "origin", str(tmp / "remote"))
        agent = SimpleNamespace(episode=lambda g: {"won": True})

        def games(family, n):
            return [Path(f"{family}-fixture/{i}/game") for i in range(n)]

        def propose(_a, _j, current, visited, skill, feedback):
            return [(i, 0, 0) for i in range(4) if (i, 0, 0) not in visited]

        self.enterContext(
            patch.multiple(
                planner,
                split=lambda _: (
                    games("fit", 48),
                    games("cert", 192),
                    games("pick_cool_then_place_in_recep", 3),
                ),
                agent=lambda _: nullcontext(agent),
                fit_skill=lambda *_: "fixture",
                propose=propose,
                evaluate=observations,
            )
        )
        self.run_dir = stop.run_path()
        self.metrics = root / relay.ORDER["11"] / "results/metrics_v5.json"

    def test_failed_revision_publishes_once_and_preserves_test_lock(self):
        with patch.object(
            publish, "publish", side_effect=AssertionError("would enter normal retries")
        ):
            stop.finish_11()
            first = relay.receipt("11", required=True)
            stop.finish_11()
            self.assertEqual(first, relay.receipt("11", required=True))
        self.assertEqual(first["commit"], relay.remote("12.12_v5"))
        self.assertEqual(len(stop.verify("11", local=True)), 7)
        d = relay.read(self.metrics)
        self.assertEqual(d["early_stop"]["skipped_revisions"], [1, 2])
        self.assertEqual(len(d["dev"]), 1)
        self.assertNotIn("units", d["dev"][0])
        self.assertTrue(d["test_locked"])
        self.assertFalse(any(self.run_dir.glob("test*")))
        self.assertFalse((self.run_dir / "freeze.json").exists())
        self.assertFalse((self.run_dir / "dev/17/1").exists())
        self.assertFalse((self.run_dir / "dev-1.json").exists())
        self.assertIn(
            "Greedy Uncertified DGM used",
            (self.metrics.parents[1] / "REPORT_v5.md").read_text(),
        )
        # This narrow exception never accepts forged settings or removes a gate.
        d["dev"][0]["details"]["transfer"]["alfworld"][stop.FULL]["success"] = 0.9
        relay.write(self.metrics, d)
        with self.assertRaises(ValueError):
            stop.verify("11")

    def test_existing_raw_rev0_is_reused_and_extra_revisions_rejected(self):
        src, spec = stop.inputs()
        relay.write(self.run_dir / "source.json", src)
        j = core.Job("11", self.run_dir, 17, 0, spec)
        row = core.run_one(j, planner.panel)
        with patch("suite5.certify.panel", side_effect=AssertionError("reran panel")):
            stop.finish_11()
        self.assertEqual(row, relay.read(self.run_dir / "dev-0.json"))
        for name in ("freeze.json", "dev-1.json", "dev-2.json", "test-42.json"):
            file = self.run_dir / name
            relay.write(file, {})
            with self.assertRaises(ValueError):
                stop.local_record()
            file.unlink()

    def test_pass_hands_off_to_original_freeze_and_locked_gates(self):
        with (
            patch.object(core, "run_one", return_value={"failed": []}),
            patch.object(publish, "publish") as normal,
        ):
            stop.finish_11()
            normal.assert_called_once_with("11")
        self.assertFalse(self.metrics.exists())

    def test_incomplete_run_does_not_advance(self):
        with (
            patch("suite5.certify.panel", side_effect=RuntimeError("interrupted")),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            stop.finish_11()
        self.assertFalse((self.run_dir / "dev-0.json").exists())
        self.assertIsNone(relay.receipt("11"))
