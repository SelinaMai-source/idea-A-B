"""CPU regression for the paired household and physical control entry point."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

from suite3 import risk
from suite4 import coevolve as study
from suite4.core import Job, config, failure


class CoevolutionPanelTest(TestCase):
    def test_bound_world_and_full_audit_loop(self):
        self.assertIs(study.env.World, risk.World)
        games = [Path("train") / str(i) / "game" for i in range(90)]
        held = [Path("held") / str(i) / "game" for i in range(4)]
        agent = MagicMock()
        agent.episode.side_effect = lambda game, variant: {
            "steps": [{"action": "open", "after": "opened"}],
            "won": bool(int(game.parent.name) % 2),
        }
        world = MagicMock()

        def sample(job, physical, choice, seed):
            self.assertIs(physical, world)
            return {"x": [1.0, (choice - 1) / 2, 0.2, 0.0], "y": seed % 2}

        with (
            TemporaryDirectory() as tmp,
            patch.object(study.env, "World", return_value=world) as create,
            patch.object(study.env, "control_episode", side_effect=sample),
            patch.object(study.actor.old, "games", return_value=games),
            patch.object(study, "tasks", return_value=held),
            patch.object(study, "agent", return_value=nullcontext(agent)),
        ):
            job = Job("12", Path(tmp), 17, 0, config("12"))
            row = study.panel(job)
        create.assert_called_once_with(study.env.TASKS[0])
        world.close.assert_called_once_with()
        self.assertEqual(set(row["scores"]), set(study.baseline.methods()))
        self.assertTrue(row["active"]["audit_limit"])
        self.assertEqual(len(row["units"]["success"]["ids"]), 2 * len(held))
        for method in row["details"].values():
            self.assertEqual(len(method["training"]), job.k)
            for step, event in enumerate(method["training"], start=1):
                self.assertLessEqual(event["audits"], 6 + 4 * step)
        failure(job.spec, row)
