"""CPU interface and checkpoint tests only. No later-stage benchmark scores."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from realv2.core import LAB, chat, digest, tokenizer, write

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
            kit = cook.Kitchen(mdp)
            bot, human = cook.net(cook.DIM), cook.net(x.size(1))
            import copy

            partner = copy.deepcopy(human)
            before = [v.clone() for v in partner.parameters()]
            state = mdp.get_standard_start_state()
            for seat in (0, 1):
                np.testing.assert_array_equal(
                    cook.human_input(kit, state, seat), cook.encode(mdp, state)[seat]
                )
            kind = cook.HUMANS[i % 3]
            with patch.object(cook, "adapt", wraps=cook.adapt) as updates:
                stats, batch = cook.episode(
                    kit, bot, human, 17, kind, 0.2, i % 2, human=partner
                )
            self.assertEqual(tuple(batch.actions.shape), (400, 2))
            self.assertEqual(float(batch.reward.sum()), stats["reward"])
            self.assertEqual(updates.call_count, 10)
            self.assertTrue(
                all(call.args[0] is partner for call in updates.call_args_list)
            )
            # An untrained PG policy can have zero sparse return and zero gradient.
            if kind == "dqn" or stats["reward"] > 0:
                self.assertTrue(
                    any(
                        not torch.equal(p, q)
                        for p, q in zip(partner.parameters(), before)
                    )
                )
            self.assertTrue(
                all(torch.equal(p, q) for p, q in zip(human.parameters(), before))
            )
            critic = torch.nn.Linear(cook.DIM, 1)
            opt = torch.optim.Adam(
                [*bot.parameters(), *critic.parameters()], lr=0.00015
            )
            cook.leader_step(bot, critic, opt, batch.human, batch, cook.FULL, 0.1)
            self.assertTrue(all(torch.isfinite(p).all() for p in bot.parameters()))

    def test_excess_and_ema(self):
        # Work by the partner never increases the actor's penalty.
        work = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]
        )
        torch.testing.assert_close(
            cook.hogging(work), torch.tensor([1.0, 0.0, 0.0, 0.0, 0.2])
        )
        partner_more = work.clone()
        partner_more[0, 1] = 1.0
        self.assertTrue((cook.hogging(partner_more) <= cook.hogging(work)).all())
        lag, ema = cook.dual_update(0.1, 0.35, 1.35, 0.35)
        self.assertAlmostEqual(ema, 0.55)
        self.assertAlmostEqual(lag, 0.105)
        self.assertEqual(cook.dual_update(0.49, 0.35, 20.0, 0.35)[0], 0.5)
        self.assertEqual(cook.dual_update(0.01, 0.35, -20.0, 0.35)[0], 0.0)

    def test_adapted_partner_and_response(self):
        import copy

        kit = cook.Kitchen(cook.OvercookedGridworld.from_layout_name("cramped_room"))
        dim = cook.encode(kit.mdp, kit.mdp.get_standard_start_state()).shape[1]
        anchor = cook.net(dim)
        old = copy.deepcopy(anchor)
        bot = cook.net(cook.DIM)
        seen = []
        adapt = cook.adapt

        def snapshot(human, partner, kind, rho, x, *args):
            with torch.no_grad():
                seen.append(human(x).clone())
            return adapt(human, partner, kind, rho, x, *args)

        with patch.object(cook, "adapt", side_effect=snapshot):
            _, batch = cook.episode(kit, bot, anchor, 17, "dqn", 0.8)
        self.assertIsNot(batch.human, anchor)
        self.assertEqual(len(seen), 10)
        torch.testing.assert_close(batch.windows[1], torch.cat(seen))
        self.assertFalse(torch.equal(seen[0], batch.human(batch.partner[:40])))
        self.assertTrue(
            all(
                torch.equal(x, y) for x, y in zip(anchor.parameters(), old.parameters())
            )
        )
        critic = torch.nn.Linear(cook.DIM, 1)
        opt = torch.optim.Adam([*bot.parameters(), *critic.parameters()], lr=0.00015)
        count = []
        original = cook.response_term

        def capture(robot, partner, *a, **kw):
            self.assertIs(partner, batch.human)
            self.assertEqual(len(opt.state), 0)
            term, n = original(robot, partner, *a, **kw)
            count.append((kw["at_windows"], term))
            return term, n

        with patch.object(cook, "response_term", side_effect=capture):
            result = cook.leader_step(
                bot, critic, opt, batch.human, batch, cook.FULL, 0.25
            )
        self.assertEqual([v[0] for v in count], [True, False])
        self.assertEqual(len(result) + 7, len(cook.TRACE))
        self.assertTrue(all(item["step"].item() == 3 for item in opt.state.values()))
        self.assertLessEqual(result[5], 1.0 + 1e-6)
        self.assertTrue(all(p.grad is None for p in anchor.parameters()))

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
            from . import basc_study as study

            key = study.key_for(study.sources())
            test = study.jobs("test", key)[0]
            with (
                patch.object(study, "BASE", job.base),
                patch.object(study, "LOCK", job.base / "freeze.json"),
            ):
                with self.assertRaisesRegex(RuntimeError, "locked"):
                    study.check_lock(test)
                write(
                    job.base / "development.json", {"dev": [{"failed": ["mechanism"]}]}
                )
                write(study.LOCK, study.decision(study.sources()))
                with self.assertRaisesRegex(RuntimeError, "gate failed"):
                    study.check_lock(test)
                write(job.base / "development.json", {"dev": [{"failed": []}]})
                with self.assertRaisesRegex(RuntimeError, "locked"):
                    study.check_lock(test)
            self.assertEqual(len(set(cook.specs())), 21)
            for n in [cook.CONFIG["dev"], cook.CONFIG["test"]]:
                a = [cook.shaping(i, n) for i in range(n)]
                self.assertEqual(a[0], 1.0)
                self.assertEqual(a[-1], 0.0)
                self.assertTrue(0.60 < a.index(0.0) / n < 0.70)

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
