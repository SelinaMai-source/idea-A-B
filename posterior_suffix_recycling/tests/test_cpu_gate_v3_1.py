from dataclasses import replace
from time import monotonic

import numpy as np
import pytest
import torch

from psr.cpu_gate_v3 import p1
from psr.cpu_gate_v3_1 import mechanism, runner, neural
from psr.cpu_gate_v3_1.common import C, TERMINAL, Trial


def test_individual_and_mean_score_outer_products_differ():
    bank = torch.tensor([[[2.0, 0.0], [0.0, 2.0]], [[-2.0, 0.0], [0.0, -2.0]]])
    joint, averaged = mechanism.metrics(bank)
    torch.testing.assert_close(joint, 2 * torch.eye(2))
    torch.testing.assert_close(averaged, torch.ones(2, 2))


def test_exact_sequence_return_and_gradient_against_augmented_second_moment():
    laws = p1.Laws()
    idx = laws.laws["Y"].index
    drift = laws.drift[idx].numpy()
    cov = laws.cov[idx][:, idx].numpy()
    weights = np.array(C["mechanism"]["old_weight"])

    def reference(w):
        action = drift @ w.T
        trans = np.vstack(([1.0, 0.0, 0.0], 0.24 * action))
        trans[1:, 1:] += 0.8 * np.eye(2)
        noise = np.zeros((3, 3))
        noise[1:, 1:] = 0.24**2 * cov + 0.01 * np.eye(2)
        loss = 0.12 * (action.T @ action) + np.diag([0.0, 1.0, 1.0])
        moment = np.eye(3)
        expected = 0.0
        for t in range(24):
            expected -= 0.99**t * (np.sum(loss * moment) + 0.12 * cov.trace())
            moment = trans @ moment @ trans.T + noise
        return expected

    w = torch.from_numpy(weights)
    ref = reference(weights)
    assert float(mechanism.expected_return("LinearSequence", w, laws)) == pytest.approx(
        ref
    )
    actual = torch.func.grad(
        lambda x: mechanism.expected_return("LinearSequence", x, laws)
    )(w)
    basis = np.eye(6).reshape(6, 3, 2)
    true = np.array(
        [
            (reference(weights + 1e-5 * d) - reference(weights - 1e-5 * d)) / 2e-5
            for d in basis
        ]
    )
    np.testing.assert_allclose(actual.numpy().ravel(), true, rtol=2e-8, atol=1e-9)


def test_score_and_kl_against_mvn_and_numerical_derivatives():
    laws = p1.Laws()
    law = laws.laws["U"]
    cov = laws.cov[law.index][:, law.index]
    d = laws.drift[law.index]
    weight = torch.tensor(C["mechanism"]["old_weight"], dtype=torch.float64)
    x = torch.tensor([[1.0, 0.5, -0.6]], dtype=torch.float64)
    path = torch.arange(16, dtype=torch.float64)[None, :] / 10

    def dist(w):
        return torch.distributions.MultivariateNormal((x @ w @ d.T)[0], cov)

    white = law.whiten(path[:, None])
    actual = (
        mechanism.scores(law, white - law.mean(x[:, None], weight), x).flatten().numpy()
    )
    score = []
    for p in torch.eye(6, dtype=torch.float64).reshape(6, 3, 2):
        score.append(
            float(
                (
                    dist(weight + 1e-5 * p).log_prob(path[0, law.index])
                    - dist(weight - 1e-5 * p).log_prob(path[0, law.index])
                )
                / 2e-5
            )
        )
    np.testing.assert_allclose(actual, score, rtol=1e-8, atol=1e-8)
    step = weight * 0.65
    reference = torch.distributions.kl_divergence(dist(weight), dist(weight + step))
    torch.testing.assert_close(mechanism.exact_kl(law, x.T @ x, step), reference)


@pytest.mark.parametrize("task", ("LinearContext", "LinearSequence"))
def test_constraint_has_no_direction_effect_at_matched_kl(task):
    rows = mechanism.evaluate(task, 34001)
    matched = {
        r["method"]: r for r in rows if r["comparison"] == "execution_kl_matched"
    }
    assert len(matched) == 6 and len({r["bank_fingerprint"] for r in rows}) == 1
    for r in matched.values():
        assert r["KL_Y"] == pytest.approx(0.01)
        assert r["KL_Y"] <= r["KL_U"] <= r["KL_X"] <= r["KL_full_latent"]
    for f in ("F_X", "F_M"):
        assert (
            matched[f + "_mean_log"]["direction"]
            == matched[f + "_log_mean"]["direction"]
        )


def test_timed_run_uses_last_available_actor_and_causal_auc(monkeypatch, tmp_path):
    clock = [0.0]

    class FakeProblem:
        def __init__(self, spec):
            self.actor = torch.nn.Linear(1, 1, bias=False)
            self.critic = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                self.actor.weight.zero_()
                self.critic.weight.zero_()
            self.bc_seconds = 0.0
            self.provenance = {"BC_sha256": None}
            self.train_seconds = 0.0

        def update(self, n):
            with torch.no_grad():
                self.actor.weight.add_(1)
            clock[0] += 2.0
            return n, {}

        def observe(self, final=False):
            return {"return": float(self.actor.weight.detach()), "success": 0.0}

        def state_dict(self):
            return self.actor.state_dict()

        def load_state_dict(self, state):
            self.actor.load_state_dict(state)

    monkeypatch.setattr(neural, "Problem", FakeProblem)
    monkeypatch.setattr(runner, "perf_counter", lambda: clock[0])
    spec = Trial("test", "T2", TERMINAL, 34001, 110421, 8192, seconds=5)
    out = runner.run(
        spec,
        monotonic() + 30,
        output=tmp_path / "results",
        checkpoints=tmp_path / "ckpt",
    )
    assert out["status"] == "COMPLETE"
    assert out["training_seconds"] == 4.0
    assert out["cutoff"]["overshoot_seconds"] == 1.0
    assert out["cutoff"]["discarded_interactions"] == 256
    assert out["interactions"] == 512 and out["final_return"] == 2.0
    assert out["auc"] == pytest.approx(0.8)
    future = out["curve"] + [{"training_seconds": 6.0, "return": 3.0}]
    with pytest.raises(ValueError, match="cutoff"):
        runner.step_auc(future, 5)
    assert replace(spec, critic_protocol="original").key != spec.key
