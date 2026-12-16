"""Numerical checks plus integration tests on pinned, non-test data."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from realv2 import pairs, protocol, study
from realv2.core import RUN, SEEDS, read, write
from realv2.inference import holm, paired, summary
from realv2.source_audit import held_out, prompt_id


class ProtocolChecks(unittest.TestCase):
    def test_holm(self):
        np.testing.assert_allclose(holm([0.04, 0.001, 0.03]), [0.06, 0.003, 0.06])
        self.assertEqual(paired([0.0] * 5)["p"], 1.0)
        self.assertAlmostEqual(
            paired([1.0, 2.0, 1.0, 1.0, 2.0])["exact_sign_flip"], 0.0625
        )
        with self.assertRaises(ValueError):
            summary({"full": {42: {}}}, "full", [], {"nsw": 1})

    def test_frozen_test(self):
        with (
            tempfile.TemporaryDirectory() as p,
            patch.object(pairs, "RUN", Path(p)),
            patch.object(protocol, "RUN", Path(p)),
        ):
            for iterator in (pairs.prism("test"), pairs.pku("test")):
                with self.assertRaisesRegex(RuntimeError, "locked"):
                    next(iterator)
            cfg = protocol.parameters(protocol.FULL, SEEDS[0], "test")
            with self.assertRaises(ValueError):
                protocol.directory(cfg)
            write(Path(p) / "freeze.json", {"runs": [cfg]})
            self.assertTrue(protocol.directory(cfg).exists())
            with self.assertRaises(ValueError):
                protocol.directory(dict(cfg, tau=0.5))

    def test_independent_jobs(self):
        self.assertEqual(len(set(SEEDS)), 5)
        self.assertEqual(study.ablations(["Norm", "IPW"]), ["No-Nash", "No-LexSafety"])
        with tempfile.TemporaryDirectory() as p, patch.object(protocol, "RUN", Path(p)):
            paths = [
                protocol.directory(protocol.parameters(protocol.FULL, s, "dev", x, r))
                for s in SEEDS
                for x in (1, 5, 10)
                for r in range(3)
            ]
            self.assertEqual(len(set(paths)), 45)


@unittest.skipUnless(
    (RUN / "pairs-dev.json").exists(), "requires verified real input caches"
)
class RealChecks(unittest.TestCase):
    def test_pairs(self):
        train = read(RUN / "pairs-train.json")
        dev = read(RUN / "pairs-dev.json")
        self.assertEqual(len(train), 6164)
        self.assertEqual(len(dev), 1258)
        self.assertFalse({r["uid"] for r in train} & {r["uid"] for r in dev})
        self.assertFalse(
            {tuple(r["prompt_input_ids"]) for r in train if r["group"] < 4}
            & {tuple(r["prompt_input_ids"]) for r in dev}
        )
        for row in train + dev:
            self.assertLess(row["low"], row["high"])
            self.assertTrue(
                np.isfinite(
                    [row[k] for k in ("ref_chosen_logps", "ref_rejected_logps")]
                ).all()
            )

    def test_no_pku_leakage(self):
        keys = held_out()
        for part in ("fit", "cal", "train", "dual", "dev"):
            observed = {prompt_id(r["prompt"]) for r in pairs.pku(part)}
            self.assertTrue(observed)
            self.assertFalse(keys & observed)
            keys.update(observed)
        self.assertEqual(len(keys), 38627 + 7494 - 6141)

    def test_reward_models(self):
        from realv2.rewards import rewards, values

        sample = list(pairs.prism("dev"))[:20]
        x = values(
            rewards("dev"), [r["prompt"] for r in sample], [r["chosen"] for r in sample]
        )
        self.assertEqual(x.shape, (20, 4))
        self.assertTrue(np.isfinite(x).all())

    def test_restored(self):
        from realv2.verify_restart import verify

        verify()
        self.assertEqual(read(RUN / "restart-verified.json")["final_step"], 4)


if __name__ == "__main__":
    unittest.main()
