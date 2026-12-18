import unittest, tempfile
from pathlib import Path
import torch
from suite3 import risk, base


class RiskTests(unittest.TestCase):
    def test_cost_stays_visible(self):
        w = risk.gate_weight(
            torch.zeros(3, 4, 40),
            torch.tensor([-2.0, -2.0, 1.0, 0.0]),
            torch.tensor([1.0, 0.0, 0.0, 0.0]),
            0,
        )
        self.assertTrue(0 < w[1] < 1)
        self.assertEqual(w[[0, 2, 3]].tolist(), [1.0, 1.0, 1.0])

    def test_pid(self):
        p = risk.PID(0)
        a = p.update(25)
        self.assertGreater(p.update(90), a)
        self.assertGreater(p.d, 0)
        for _ in range(40):
            v = p.update(0)
        self.assertEqual(v, 0)

    def test_cost_gradients_independent(self):
        def once(feedback):
            torch.manual_seed(13)
            model = risk.Dual(3, 2, risk.FULL, 0)
            model.buffer = torch.randn(96, 11)
            model.buffer[:, -1] = 0
            model.buffer[:, 5] = feedback
            model.sac()
            return [x.detach() for x in model.cost.parameters()]

        for a, b in zip(once(0.0), once(-10.0), strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_test_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            decision = dict(seed=17, revision=0, failed=["cost"])
            base.write(root / "dev-r0.json", decision)
            with self.assertRaises(ValueError):
                base.lock(root, 0, decision)
            decision["failed"] = []
            base.write(root / "dev-r0.json", decision)
            base.lock(root, 0, decision)
            self.assertEqual(base.allow(root, 42, 0), "test")
            base.write(root / "dev-r0.json", dict(decision, failed=["x"]))
            with self.assertRaises(ValueError):
                base.allow(root, 42, 0)
