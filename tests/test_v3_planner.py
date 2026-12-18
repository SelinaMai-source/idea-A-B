"""The operational target and validation of native replay checkpoints."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from realv2.core import write
from suite3.reflect import plan_target, planner_input


class PlannerTests(unittest.TestCase):
    def test_target_convention(self):
        self.assertIsNone(plan_target([0, 7]))
        self.assertEqual(plan_target([7, 7, 8, 9]), 1)
        self.assertEqual(plan_target([7, 7, 0, 6]), 1)

    def test_checkpoint_identity(self):
        with TemporaryDirectory() as folder:
            game = Path(folder) / "game"
            game.write_bytes(b"initial")
            progress = Path(folder) / "oracle" / "task.progress"
            episode = {"steps": [{"action": "look", "after": "feedback"}]}
            info = planner_input(game, episode, progress)
            self.assertFalse(info["prefix"])
            for bad in [[0, 1, 2], [-1], [1.5]]:
                write(progress, {"trace": info["trace"], "lengths": bad})
                self.assertRaises(ValueError, planner_input, game, episode, progress)
            write(progress, {"trace": info["trace"], "lengths": [4]})
            self.assertEqual(planner_input(game, episode, progress)["prefix"], [4])
            episode["steps"][0]["after"] = "mismatch"
            self.assertRaises(ValueError, planner_input, game, episode, progress)
            episode["steps"][0]["after"] = "feedback"
            game.write_bytes(b"changed")
            self.assertRaises(ValueError, planner_input, game, episode, progress)
