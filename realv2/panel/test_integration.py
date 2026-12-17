"""CPU interface and checkpoint tests only. No later-stage benchmark scores."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from realv2.core import LAB, chat, digest, read, tokenizer, write

from . import cook, memory, reflection, risk, run, stop
from .common import Job, seed_all


class Interfaces(unittest.TestCase):
    def setUp(self):
        seed_all(17)

    def test_games(self):
        for i, name in enumerate(cook.LAYOUTS):
            mdp = cook.OvercookedGridworld.from_layout_name(name)
            x, y = cook.examples(mdp, name)
            self.assertEqual(y.unique().tolist(), list(range(6)))
            self.assertEqual(x.shape[0], y.shape[0])
            bot, human = cook.net(x.size(1)), cook.net(x.size(1))
            _, batch = cook.episode(mdp, bot, human, 17, cook.HUMANS[i % 3], 0.2, i % 2)
            self.assertEqual(tuple(batch[1].shape), (400, 2))
            cook.leader_step(bot, human, batch, cook.FULL, 0.2, [], 0.1, 0)
            self.assertTrue(all(torch.isfinite(p).all() for p in bot.parameters()))

    def test_streams_and_dual(self):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            LAB / "models/qwen-vl", local_files_only=True
        )
        for name in ("cook", "meld"):
            for part in ("train", "dev"):
                x, y = stop.streams(name, part)
                self.assertTrue(chat(tok, x[0][0]))
                self.assertTrue(y.any() and not y.all(1).all())
                # A deterministic prefix-measurable predicate exercises the tree.
                scores = np.asarray([[len(s) % 2 for s in row] for row in x])
                stats = stop.evaluate(scores, y, 17)
                self.assertGreaterEqual(
                    stats["auc"] + 1e-9, stats["threshold_path_auc"]
                )
                self.assertGreaterEqual(stats["exact_tree_gap"], -1e-9)
                self.assertGreaterEqual(
                    stats["dual_gap"] + 1e-9, stats["exact_tree_gap"]
                )

    def test_reader(self):
        rubric = memory.grader()
        with memory.DATA.open("rb") as f:
            i, record = next(
                (i, item)
                for i, item in enumerate(memory.ijson.items(f, "item", use_float=True))
                if int(digest("long-v2-" + item["question_id"])[:8], 16) % 5 == 0
            )
        for source in ("bm25", "stella"):
            order, _ = memory.rank_cache(i, record, source)
            self.assertEqual(sorted(order), list(range(len(order))))
        self.assertIn(
            record["question"],
            rubric(
                record["question_type"],
                record["question"],
                record["answer"],
                "",
                abstention="_abs" in record["question_id"],
            ),
        )
        self.assertTrue(np.isfinite(memory.priority(1.0, 0.0, 0.01)))

    def test_command_replay(self):
        tok = tokenizer()
        env = reflection.Bridge()
        try:
            game = str(reflection.games("train")[0])
            s = env.ask(game=game)
            self.assertTrue(s["legal"])

            def uniform(prefix, digits):
                for d in digits:
                    self.assertEqual(len(tok.encode(d, add_special_tokens=False)), 1)
                return np.ones(len(digits)) / len(digits)

            for n in [len(s["legal"]), 10, 52, 109]:
                codes = [str(i).zfill(len(str(n - 1))) for i in range(n)]
                j, prob = reflection.choose_code(codes, uniform, 17)
                self.assertTrue(0 <= j < n and 0 < prob <= 1)
            a = s["legal"][0]
            t = env.ask(act=a)
            self.assertEqual(env.ask(game=game), s)
            self.assertEqual(env.ask(act=a), t)
        finally:
            env.close()

    def test_physics_and_restart(self):
        torch.set_num_threads(1)
        for name in risk.TASKS:
            env = risk.World(name)
            try:
                x = env.reset(17)
                self.assertEqual(x.numel(), env.n)
                if name != risk.TASKS[0]:
                    self.assertTrue(
                        torch.isfinite(env.step(torch.zeros(env.m))[0]).all()
                    )
                    continue
                actor = risk.Learner(env.n, env.m, "PPO-Lagrangian", 0)
                batch = []
                for _ in range(32):
                    with torch.no_grad():
                        a, lp, raw = risk.policy(actor.actor, x)
                    y, r, c, done, _ = env.step(a)
                    batch.append(
                        (
                            x,
                            a,
                            torch.tensor(r),
                            torch.tensor(c),
                            y,
                            torch.tensor(float(done)),
                            raw,
                            lp,
                        )
                    )
                    x = y
                actor.update_ppo(batch)
                with tempfile.TemporaryDirectory() as d:
                    path = Path(d) / "resume.pt"
                    for mode in (risk.FULL, "WCSAC", "CVaR-no-Gate", "Mean-Only"):
                        agent = risk.Learner(env.n, env.m, mode, 1)
                        agent.buffer = torch.stack(
                            [torch.cat([t.flatten() for t in row[:6]]) for row in batch]
                        )
                        agent.sac()
                        agent.checkpoint(path, 1)
                        agent.sac()
                        other = risk.Learner(env.n, env.m, mode, 1)
                        self.assertEqual(other.resume(path), 1)
                        other.sac()
                        for x1, x2 in zip(
                            agent.models.parameters(),
                            other.models.parameters(),
                            strict=True,
                        ):
                            self.assertTrue(torch.equal(x1, x2))
            finally:
                env.close()

    def test_mask(self):
        # Pure unit test for the protection invariants. These tensors never
        # enter training, the environment or an experiment report.
        v = torch.zeros(3, 32, risk.NQ)
        v[0, :4] = 8
        v[1:, 1] = -3
        cost = torch.zeros(32)
        cost[2] = 1
        feedback = -torch.ones(32)
        feedback[3] = 4
        for rev in range(3):
            weight = risk.mask_weight(v, feedback, cost, rev)
            self.assertLess(weight[0], 1)
            self.assertTrue((weight[1:] == 1).all())

    def test_development_gate_and_cache(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("realv2.panel.common.LAB", Path(d)),
            patch.object(run, "LAB", Path(d)),
        ):
            job = Job("04", "dev", 17, 0, (), "probe")
            self.assertEqual(job.cached("test", lambda: 42), 42)
            self.assertEqual(job.cached("test", lambda: self.fail("cache miss")), 42)
            # Exercise the controller in isolation. No test data or publication.
            with (
                patch("realv2.setup.panel_audit.main"),
                patch.object(run, "panel", return_value={}) as panel,
                patch.object(run, "publish"),
                patch.object(cook, "gate", return_value=list(cook.OPTIONAL)),
            ):
                run.run("04")
                self.assertEqual(panel.call_count, 4)
                self.assertEqual(panel.call_args.args[-1], ["Inertia"])
                self.assertFalse((job.base / "freeze.json").exists())
                self.assertEqual(
                    read(job.base / "done.json")["status"], "negative dev, test locked"
                )

    def test_lock(self):
        import json

        with (
            tempfile.TemporaryDirectory() as d,
            patch("realv2.panel.common.LAB", Path(d)),
        ):
            for stage in run.ORDER:
                key = digest(json.dumps(run.fingerprint(stage), sort_keys=True))[:16]
                job = Job(stage, "test", 42, 0, (), key)
                write(
                    job.base / "freeze.json", {"key": key, "revision": 1, "removed": []}
                )
                with self.assertRaisesRegex(RuntimeError, "locked"):
                    run.worker(job)


if __name__ == "__main__":
    unittest.main()
