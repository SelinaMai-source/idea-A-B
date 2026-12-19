"""Test isolation on artificial game IDs without loading held-out benchmark data."""

import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from suite4.core import Job
from suite5.core import config

env = import_module("11_CERT_RSI.env_v5")


def games(part):
    train = (
        "pick_and_place_simple",
        "pick_clean_then_place_in_recep",
        "pick_two_obj_and_place",
    )
    return [
        Path(part) / f"{family}-x" / f"{part}-{family}-{i}" / "game.tw-pddl"
        for family in (*train, *sorted(env.RESERVED))
        for i in range(410 if part == "train" else 3)
    ]


class Families(unittest.TestCase):
    def test_disjoint_rounds_and_reserved_transfer(self):
        spec = config("11")
        prior = set()
        with patch.object(env.actor.old, "games", side_effect=games) as load:
            for rev in range(3):
                j = Job("11", Path("."), 17, rev, spec)
                fit, cert, held = env.split(j)
                self.assertEqual([len(fit), len(cert)], [48, 192])
                self.assertEqual({env.family(g) for g in held}, {env.DEV_FAMILY})
                self.assertFalse(set(fit + cert) & prior)
                self.assertFalse({env.family(g) for g in fit + cert} & env.RESERVED)
                prior.update(fit + cert)
            self.assertNotIn("valid_unseen", [r.args[0] for r in load.call_args_list])
            for seed in spec["seeds"]:
                fit, cert, held = env.split(Job("11", Path("."), seed, 1, spec))
                self.assertEqual([len(fit), len(cert)], [96, 384])
                self.assertFalse(set(fit + cert) & prior)
                self.assertFalse(set(fit) & set(cert))
                self.assertEqual({env.family(g) for g in held}, env.TRANSFER_FAMILIES)
                self.assertTrue(all(g.parts[0] == "valid_unseen" for g in held))

    def test_insufficient_certification_pool_fails_closed(self):
        with (
            patch.object(env.actor.old, "games", return_value=games("train")[:1000]),
            self.assertRaises(ValueError),
        ):
            env.split(Job("11", Path("."), 17, 0, config("11")))
