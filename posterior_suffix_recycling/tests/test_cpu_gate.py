import copy
import itertools
import torch
import pytest
from psr.cpu_gate.posterior import fork_weights, candidates, Kernel
from psr.cpu_gate.learn import actor
from psr.envs.chunk import execute_chunk
from psr.evaluation.robot import generate
from psr.samplers.strict import (
    Chain,
    OldDensityCache,
    candidate_log_density,
    log_ratio_average,
    ppo_loss,
    weighted_log_ratio,
)
from psr.utils import model_hash


def test_chunk_success_is_any_primitive_success():
    class Env:
        successes = iter([True, False])

        def step(self, action):
            return None, 0.0, False, False, {"success": next(self.successes)}

    result = execute_chunk(Env(), [0, 0], 2)
    assert result.chunk_any_success and not result.info["success"] and result.kappa == 2


def test_fpo_zero_noise_diagnostic_preserves_stochastic_deployment():
    net = actor("T1")
    x = torch.zeros(2, 4)
    g = torch.Generator().manual_seed(110)
    before = g.get_state()
    a, _ = generate(net, "fpo_adapted", x, g, Chain(), True)
    assert torch.equal(g.get_state(), before)
    b, _ = generate(net, "fpo_adapted", x, g, Chain(), False)
    assert not torch.equal(a, b) and not torch.equal(g.get_state(), before)


def test_exact_soft_fork_as_bernoulli_conditioning():
    alpha = torch.tensor([[0.2, 0.5, 0.91]], dtype=torch.float64)
    ratios = torch.tensor([[0.2, 3.0, 0.7, 1.8]], dtype=torch.float64)
    w = fork_weights(alpha, 4)
    mean = 0.0
    for outcomes in itertools.product([0, 1], repeat=3):
        draws = torch.tensor([outcomes])
        p = torch.where(draws.bool(), alpha, 1 - alpha).prod()
        mean += p * (fork_weights(draws, 4) * ratios).sum()
    torch.testing.assert_close(mean, (w * ratios).sum())
    assert (w >= 0).all() and w.sum().item() == 1.0


@pytest.mark.parametrize("mode", ["terminal_only_exact", "full_joint_exact"])
def test_cache_gradient_and_snapshot_binding(mode):
    gen = torch.Generator().manual_seed(119)
    old = actor("T1").double().requires_grad_(False)
    new = copy.deepcopy(old).requires_grad_(True)
    with torch.no_grad():
        next(new.parameters()).add_(0.0001)
    chain = Chain()
    obs = torch.randn(8, 4, generator=gen, dtype=torch.float64)
    raw, _ = chain.sample(old, obs, gen)
    states = (
        raw[:, None]
        if mode == "full_joint_exact"
        else candidates(chain, old, obs, raw, Kernel("psr"), gen)[0]
    )
    binding = (3, model_hash(old), mode, chain)
    cache = OldDensityCache.create(chain, old, obs, states, mode, binding)
    idx = torch.tensor([0, 2, 3, 6])
    with pytest.raises(ValueError):
        cache.lookup((4, *binding[1:]), idx)
    r1 = weighted_log_ratio(
        candidate_log_density(chain, new, obs[idx], states[idx], mode)
        - cache.lookup(binding, idx)
    )
    r2 = log_ratio_average(chain, new, old, obs[idx], states[idx], mode)[0]
    advantage = torch.arange(4) - 2
    loss1, loss2 = ppo_loss(r1, advantage), ppo_loss(r2, advantage)
    torch.testing.assert_close(loss1, loss2)
    for a, b in zip(
        torch.autograd.grad(loss1, new.parameters()),
        torch.autograd.grad(loss2, new.parameters()),
    ):
        torch.testing.assert_close(a, b)


def test_grid_table_matches_official_step_and_stops_chunk():
    import numpy as np
    from psr.cpu_gate.tasks import Grid, grid_transitions

    official = Grid(520)
    positions, rewards, done = grid_transitions()
    for pos, raw in [
        ([12, 2], [0.3, -1.7]),
        ([0, 8], [-0.9, 0.5]),
        ([24, 22], [0.9, 0.9]),
    ]:
        official.env.pos = np.array(pos)
        official.env.steps = 0
        move = np.rint(np.clip(raw, -1, 1)).astype(int) + 1
        key = (*pos, *move)
        _, reward, terminal, _, _ = official.step(raw)
        assert np.array_equal(official.env.pos, positions[key])
        assert rewards[key] == reward and done[key] == terminal
    official.env.pos = np.array([12, 2])
    outcome = official.chunk(np.array([[0.2, -1.0], [-1.0, +1.0]]))
    assert outcome.kappa == 1 and outcome.terminated and outcome.chunk_any_success


def test_bridge_guide_depends_on_final_prefix_only():
    from psr.cpu_gate.posterior import gaussian_guide

    net = actor("T1").double().requires_grad_(False)
    chain = Chain()
    obs = torch.zeros(2, 4, dtype=torch.float64)
    trace, _ = chain.sample(net, obs, torch.Generator().manual_seed(132))
    altered = trace.clone()
    altered[:, :-1] += 9
    shape = (chain.L, net.H, net.action_dim)
    m1, c1 = gaussian_guide(chain, net, obs, trace, shape, "final", "full")
    m2, c2 = gaussian_guide(chain, net, obs, altered, shape, "final", "full")
    assert torch.equal(m1, m2) and torch.equal(c1, c2)
    assert not m1.requires_grad and not c1.requires_grad


def test_tiny_widths_and_production_actor_keys():
    from psr.models.flow import Actor, Critic

    tiny = actor("T1")
    assert [
        layer.out_features for layer in tiny.net if isinstance(layer, torch.nn.Linear)
    ] == [64, 64, 8]
    critic = Critic(4, hidden_dims=(64, 64))
    assert [
        layer.out_features for layer in critic.net if isinstance(layer, torch.nn.Linear)
    ] == [64, 64, 1]
    prod = Actor()
    assert [
        layer.out_features for layer in prod.net if isinstance(layer, torch.nn.Linear)
    ] == [256, 256, 256, 28]
    assert "net.6.weight" in prod.state_dict()
