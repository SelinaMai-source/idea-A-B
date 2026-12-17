"""Fixed before gameplay. Float64, central h=1e-5, error 1e-9.
Follower loss y' (A+mu I)y/2 - x'y. Leader loss ||x+y-t||²/2.
A=diag(.25,1.25), mu=.25, t=(1,.25), x0=y0=0, eta=1.
Eight terms give relative error 1/256. Outer SGD rate .05.
"""

import unittest
import torch
from realv2.panel.basc_math import correction, magnitude, neumann, trust


class Sign(unittest.TestCase):
    def test_quadratic(self):
        dtype = torch.float64
        x = torch.zeros(2, dtype=dtype, requires_grad=True)
        y = torch.zeros_like(x, requires_grad=True)
        target = torch.tensor([1.0, 0.25], dtype=dtype)
        A = torch.diag(torch.tensor([0.25, 1.25], dtype=dtype))
        mu = 0.25
        M = A + mu * torch.eye(2, dtype=dtype)

        def objective(z):
            return 0.5 * (z + torch.linalg.solve(M, z) - target).square().sum()

        leader = 0.5 * (x + y - target).square().sum()
        follower = 0.5 * y @ M @ y - x @ y
        gl = torch.autograd.grad(leader, y, retain_graph=True)
        gf = torch.autograd.grad(follower, y, create_graph=True)
        direct = torch.autograd.grad(leader, x, retain_graph=True)[0]

        def total(v, sign=1.0):
            return torch.autograd.grad(
                leader + sign * correction(gf, v), x, retain_graph=True
            )[0]

        analytic = -target * (1 + 1 / M.diag())
        h = 1e-5
        finite = torch.stack(
            [
                (objective(x + h * d) - objective(x - h * d)) / (2 * h)
                for d in torch.eye(2, dtype=dtype)
            ]
        )
        exact = total([torch.linalg.solve(M, gl[0])])
        for v in (finite, exact):
            torch.testing.assert_close(v, analytic, rtol=0, atol=1e-9)
        inv = neumann(gl, lambda v: [A @ v[0]], 1.0, mu, 8)
        torch.testing.assert_close(
            inv[0], (1 - 2**-8) * torch.linalg.solve(M, gl[0]), rtol=0, atol=1e-12
        )
        torch.testing.assert_close(total(inv), exact, rtol=0, atol=0.008)
        self.assertGreater(float((total(inv, -1.0) - exact).norm()), 1.0)
        clipped = trust(inv, 2.0)
        self.assertAlmostEqual(float(magnitude(clipped)), 1.0, places=12)
        lola = total([0.02 * gl[0]])
        scaled = total(trust(inv, 0.02))
        torch.testing.assert_close(scaled - direct, 0.02 * (total(inv) - direct))
        scores = {
            name: -objective(x.detach() - 0.05 * g).item()
            for name, g in [
                ("direct", direct),
                ("LOLA", lola),
                ("scaled", scaled),
                ("flipped", total(trust(inv, 0.02), -1.0)),
            ]
        }
        self.assertGreater(scores["scaled"], max(scores["direct"], scores["LOLA"]))
        self.assertLess(scores["flipped"], scores["direct"])
        print(
            "derivative",
            analytic.tolist(),
            "finite",
            finite.detach().tolist(),
            "exact",
            exact.tolist(),
            "K8",
            total(inv).tolist(),
            "utilities",
            scores,
        )


if __name__ == "__main__":
    unittest.main()
