"""Interface, causality, learning, and decision-rule regression tests."""

import ast
import inspect
import unittest
from dataclasses import fields
from unittest.mock import patch

import numpy as np
import torch

from realv2.core import SEEDS
from realv2.panel.common import seed_all
from realv2.panel.kitchen import DIM, net

from . import leader, method
from .analysis import ALL, screen
from .leader import PPO, Leader
from .method import Commitment, shortfall, targets
from .public import BB, COSTS, FULL, MF, NOH, NOI, VARIANTS, WB, WIDTH, N, Public


def synthetic():
    x = torch.randn(N, DIM)
    return Public(
        x,
        x.clone(),
        torch.randint(0, 6, (N, 2)),
        20 * torch.rand(N).gt(0.98).float(),
        torch.rand(N),
        torch.rand(N, 2),
        torch.rand(50, WIDTH),
    )


class Tests(unittest.TestCase):
    def setUp(self):
        seed_all(42)
        self.base = net(DIM)
        self.b = synthetic()

    def test_no_private_inputs(self):
        self.assertEqual(
            [f.name for f in fields(Public)],
            [
                "state",
                "visible_partner_state",
                "actions",
                "sparse",
                "training_reward",
                "work",
                "summaries",
            ],
        )
        for module in [leader, method]:
            tree = ast.parse(inspect.getsource(module))
            refs = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            self.assertFalse(
                refs.intersection(
                    {
                        "world",
                        "anchor",
                        "human",
                        "cost",
                        "c_effort",
                        "adapt",
                        "simulator",
                    }
                )
            )
        # Poison the parameter accessor of a private BC network. No black-box
        # forward pass or gradient step may call it. Oracle data are rejected.
        private = net(105)
        with patch.object(
            private, "parameters", side_effect=AssertionError("access")
        ) as trap:
            for n in [BB, MF, *VARIANTS]:
                m = (
                    Commitment(self.base, n, 0)
                    if n in VARIANTS
                    else Leader(self.base, n)
                )
                trainer = PPO(m)
                with self.assertRaises(ValueError):
                    trainer.update(self.b, privileged=private)
                with patch.object(
                    torch.nn.Module,
                    "parameters",
                    side_effect=AssertionError("model inspection"),
                ):
                    m.replay(self.b.summaries)
                trainer.update(self.b)
            trap.assert_not_called()
        with self.assertRaises(ValueError):
            PPO(Leader(self.base, WB)).update(self.b)

    def test_online_replay_and_history(self):
        for n in VARIANTS:
            m = Commitment(self.base, n, 0)
            with torch.no_grad():
                m.actor[0].weight[:, DIM:].normal_(std=0.05)
            controller = m.controller()
            context, _ = m.replay(self.b.summaries)
            for i, x in enumerate(self.b.summaries):
                state = self.b.state[40 * i]
                ref = m.actor(torch.cat([state, context[i * 40]]))
                np.testing.assert_allclose(
                    controller.logits(state.numpy()), ref.detach().numpy(), atol=1e-5
                )
                controller.observe(x)
            self.assertEqual(context.abs().sum().item() == 0, n == NOH)
            other = self.b.summaries.clone()
            other[10:] *= 0
            torch.testing.assert_close(m.replay(other)[0][:440], context[:440])
            torch.testing.assert_close(
                targets(other)[:10], targets(self.b.summaries)[:10]
            )

    def test_penalty_and_gradients(self):
        s = self.b.summaries
        s[:, 0] = 0.5
        s[:, 2] = 0
        short = shortfall(s, torch.ones(50), 2)
        self.assertEqual(short[0].item(), 0.5)
        self.assertEqual(short[1].item(), 1.0)
        for n in (FULL, NOI):
            m = Commitment(self.base, n, 0)
            before = m.actor[0].weight.detach().clone()
            diag = PPO(m).update(self.b)
            self.assertEqual(diag["ic_penalty"] > 0, n == FULL)
            self.assertGreater(
                (m.actor[0].weight[:, DIM:] - before[:, DIM:]).abs().sum(), 0
            )

    def test_restart(self):
        import copy

        m = Commitment(self.base, FULL, 0)
        first = PPO(m)
        first.update(self.b)
        restart = PPO(Commitment(self.base, FULL, 0))
        restart.load(copy.deepcopy(first.checkpoint()))
        first.update(self.b)
        restart.update(self.b)
        for p, q in zip(m.parameters(), restart.policy.parameters(), strict=True):
            torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_simulator_boundary(self):
        # Intervene on hidden cost while fixing public actions through a
        # no-op learner. Neither leader nor surrogate can distinguish worlds.
        from realv2.panel import cook as c

        from . import world

        mdp = c.OvercookedGridworld.from_layout_name("cramped_room")
        kit = c.Kitchen(mdp)
        anchor = net(c.encode(mdp, mdp.get_standard_start_state()).shape[1])
        m = Leader(self.base, BB)
        with patch.object(world, "adapt") as update:
            a, u, private = world.play(kit, m, anchor, 84, "pg", 0.0, 0, surrogate=True)
            b, v, other = world.play(kit, m, anchor, 84, "pg", 1.0, 0, surrogate=True)
        self.assertIsNone(private)
        self.assertIsNone(other)
        self.assertEqual(update.call_count, 100)
        self.assertEqual(
            len({id(call.args[0]) for call in update.call_args_list[:50]}), 1
        )
        self.assertEqual(
            [i for i, call in enumerate(update.call_args_list[:50]) if call.args[-1]],
            [9, 19, 29, 39, 49],
        )
        self.assertEqual(a, b)
        for field in fields(Public):
            torch.testing.assert_close(getattr(u, field.name), getattr(v, field.name))
        torch.testing.assert_close(v.sparse, v.training_reward)
        self.assertEqual(len({i for i in v.actions[:, 0].tolist()}), 6)

    def test_gate_includes_ties(self):
        from .analysis import ENDPOINTS

        data = {
            n: {
                str(c): {
                    "seeds": {
                        str(s): {k: int(n == FULL) for k in ENDPOINTS} for s in SEEDS
                    }
                }
                for c in COSTS
            }
            for n in ALL
        }
        a = screen(data)
        self.assertTrue(a["passed"])
        self.assertEqual(len(a["comparisons"]), 36)
        for s in SEEDS:
            data[BB]["0.6"]["seeds"][str(s)]["cumulative"] = 1
        self.assertFalse(screen(data)["passed"])
        for s in SEEDS:
            data[NOI]["0.0"]["seeds"][str(s)]["e5_soups"] = 2
        self.assertEqual(len(screen(data)["failed"]), 2)


if __name__ == "__main__":
    unittest.main()
