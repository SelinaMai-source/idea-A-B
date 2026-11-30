from dataclasses import replace
import math

import gymnasium as gym
import numpy as np
import pytest
import torch

from psr.cpu_gate_v3 import p0, p1
from psr.cpu_gate_v3.common import digest, rng
from psr.cpu_gate_v3.neural import Pendulum, pendulum_step
from psr.cpu_gate_v3.objectives import CrossFittedGate, gate_loss, logmean, trust_step
from psr.cpu_gate_v3.runner import Run, fingerprint, run, validate_completed


def test_linear_density_ratio_against_transition_product():
    obs = torch.rand((56, 2), generator=rng(109), dtype=torch.float64)
    old, new = p1.Actor(), p1.Actor()
    with torch.no_grad():
        new.weight.copy_(
            torch.randn((3, 2), generator=rng(293), dtype=torch.float64) * 0.1
        )
    x, _ = p1.CHAIN.sample(old, obs, rng(293))
    laws = p1.Laws()
    for mode, representation in (
        ("full_joint_exact", "full"),
        ("terminal_only_exact", "X"),
    ):
        law = laws.laws[representation]
        raw = law.whiten(x.flatten(1))
        lr = law.score(raw, p1.features(obs), new.weight) - law.score(
            raw, p1.features(obs), old.weight
        )
        ref = p1.CHAIN.log_density(new, obs, x, mode) - p1.CHAIN.log_density(
            old, obs, x, mode
        )
        torch.testing.assert_close(lr, ref)
    candidates = laws.posterior(old, obs, x.flatten(1), rng(23), 8)
    torch.testing.assert_close(
        candidates[:, :, laws.laws["U"].index],
        x.flatten(1)[:, None, laws.laws["U"].index].expand(-1, 8, -1),
    )
    conditional = laws.laws["U"]
    torch.testing.assert_close(
        conditional.kl(p1.features(obs), old.weight),
        torch.zeros((), dtype=torch.float64),
    )
    assert laws.laws["Y"].kl(p1.features(obs), new.weight) <= conditional.kl(
        p1.features(obs), new.weight
    )


def test_crossfit_prediction_never_uses_labels_in_its_test_fold():
    x = torch.randn((20, 5), generator=rng(512))
    groups = torch.arange(20) % 2
    base = CrossFittedGate(5, 197, 5)
    alt = CrossFittedGate(5, 197, 5)
    labels = torch.linspace(0.9, 1.1, 20)
    changed = labels.clone()
    changed[groups == 1] *= 2.0
    a = base.predict(x, groups, labels)
    b = alt.predict(x, groups, changed)
    assert torch.all(a > 0) and not a.requires_grad
    assert torch.equal(a[groups == 1], b[groups == 1])
    assert not torch.allclose(a[groups == 0], b[groups == 0])
    with pytest.raises(FloatingPointError):
        base.predict(x, groups, labels * math.inf)


def test_oracle_gate_detached_and_sign_aware():
    log_r = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    gate = torch.tensor([1.3, 1.1, 0.7, 0.9], requires_grad=True)
    a = torch.tensor([1.0, 1.0, -1.0, -1.0])
    loss = gate_loss(log_r, gate, a)
    loss.backward()
    torch.testing.assert_close(
        log_r.grad, torch.tensor([0.0, -0.25, 0.0, 0.25], dtype=torch.float64)
    )
    assert gate.grad is None
    torch.testing.assert_close(
        logmean(torch.zeros((4, 8), dtype=torch.float64)),
        torch.zeros(4, dtype=torch.float64),
    )


def test_trust_region_line_search_and_iid_tightening():
    obs = torch.rand((64, 2), generator=rng(45), dtype=torch.float64)
    old, actor = p1.Actor(), p1.Actor()
    laws = p1.Laws()
    states, _ = p1.CHAIN.sample(old, obs, rng(88))
    candidates = laws.posterior(old, obs, states.flatten(1), rng(125))
    law = laws.laws["X"]
    x = law.whiten(candidates)
    design = p1.features(obs)[:, None]

    def fn(p):
        return law.score(x, design, p[0])

    advantage = states[:, -1, 0, 0]

    def actual_kl(before, after):
        return {
            "actual_kl": float(
                laws.laws["Y"].kl(p1.features(obs), after[0] - before[0])
            )
        }

    stats = trust_step(tuple(actor.parameters()), fn, advantage, 0.01, True, actual_kl)
    assert stats["line_search_accepted"] and stats["empirical_bound"] <= 0.01
    assert stats["empirical_tightening"] >= -1e-14
    assert stats["actual_kl"] > 1e-5
    assert stats["actual_kl"] == actual_kl((old.weight,), (actor.weight,))["actual_kl"]
    assert stats["directional_fisher_tightening"] >= -1e-14


def test_official_pendulum_reward_and_dynamics():
    sim = gym.make("Pendulum-v1").unwrapped
    for seed in [12, 58, 134]:
        result = Pendulum(seed)
        obs, _ = sim.reset(seed=seed)
        np.testing.assert_allclose(obs, result.obs, rtol=1e-7)
        torque = np.linspace(-2.0, 2.0, 200)
        for action in torque:
            next_state, r = pendulum_step(result.physics, action)
            observation, reward, _, _, _ = sim.step(np.array([action]))
            np.testing.assert_allclose(next_state, sim.state, atol=1e-12, rtol=1e-12)
            assert abs(r - reward) < 1e-12
            actual = result.step(np.array([action]))
            np.testing.assert_allclose(observation, actual[0], rtol=1e-7)
    sim.close()


def test_exact_executor_record():
    rows = p0.selection()
    tail = {
        r["update"]: r
        for r in rows
        if r["state"] == 0 and r["executor"] == "tail_dependent"
    }
    assert tail["naive_prefix"]["mean_ratio"] == 0.75
    assert (
        tail["full_augmented_joint"]["mean_ratio"]
        == tail["exact_execution_record"]["mean_ratio"]
        == 1
    )


def test_fingerprint_and_interrupted_resume(tmp_path):
    spec = Run("test", "LinearSequence", "terminal", 33101, 65201, 512)
    interrupted = run(
        spec, stop_updates=1, output=tmp_path / "resume", checkpoints=tmp_path / "state"
    )
    assert interrupted["status"] == "INCOMPLETE"
    complete = run(spec, output=tmp_path / "resume", checkpoints=tmp_path / "state")
    continuous = run(
        spec, output=tmp_path / "continuous", checkpoints=tmp_path / "other"
    )
    assert (
        complete["auc"] == continuous["auc"]
        and complete["final_return"] == continuous["final_return"]
    )
    validate_completed(complete, complete["fingerprint"])
    for changed in (replace(spec, lr=0.005), replace(spec, eval_seed=65202)):
        distinct = digest(fingerprint(changed, p1.Problem(changed)))
        with pytest.raises(ValueError, match="fingerprint"):
            validate_completed(complete, distinct)


def test_shared_guide_respects_pendulum_observation_shape():
    from psr.cpu_gate_v3.neural import CHAIN, Problem, collect
    from psr.cpu_gate_v2.components import METHODS

    model = Problem(Run("test", "Pendulum-v1", "shared_rank8", 33001, 65101, 512))
    batch, _ = collect(model, model.actor, 256)
    obs, _, trace, *_ = batch
    states, weights, diag = model.posterior(
        CHAIN, model.actor, obs, trace, METHODS["shared_rank8"], model.random
    )
    assert states.shape[:2] == (len(obs), 4)
    torch.testing.assert_close(
        states[:, :, -1, :2], trace[:, None, -1, :2].expand(-1, 4, -1, -1)
    )
    torch.testing.assert_close(
        weights.sum(1), torch.ones(len(obs), dtype=torch.float64)
    )
    assert 0.0 <= diag["acceptance"] <= 1.0
