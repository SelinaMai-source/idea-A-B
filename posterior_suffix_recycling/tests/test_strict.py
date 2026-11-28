import copy
import math
import pytest
import torch
from psr.models.flow import Actor
from psr.samplers.strict import Chain, normal_logp, log_ratio_average, ppo_loss
from psr.envs.chunk import execute_chunk, gae


def fixture(K=2, L=4):
    torch.manual_seed(11)
    torch.set_num_threads(4)
    a = Actor(hidden=16).double()
    obs = torch.randn(12, 23, dtype=torch.float64)
    # Actor input dtype follows observations; sample default floating dtype is FP32.
    a = a.float()
    obs = obs.float()
    g = torch.Generator().manual_seed(19)
    c = Chain(K=K, L=L)
    z, lp = c.sample(a, obs, g)
    old = copy.deepcopy(a).requires_grad_(False)
    return a, old, obs, c, z, lp, g


def test_rollout_density_and_normal_sum():
    a, _, o, c, z, lp, _ = fixture()
    torch.testing.assert_close(
        lp, c.log_density(a, o, z, "full_joint_exact"), rtol=1e-7, atol=1e-8
    )
    manual = (
        torch.distributions.Normal(torch.zeros_like(z[:, 0]).double(), 1)
        .log_prob(z[:, 0].double())
        .sum((-1, -2))
    )
    for l in range(c.L):
        manual += normal_logp(z[:, l + 1], c.mean(a, z[:, l], o, l), c.sigma).sum(
            (-1, -2)
        )
    torch.testing.assert_close(lp, manual)


def test_terminal_integral_only_final_suffix():
    a, _, o, c, z, _, _ = fixture()
    full = c.log_density(a, o, z, "full_joint_exact")
    q = c.log_density(a, o, z)
    last = normal_logp(
        z[:, -1, c.K :], c.mean(a, z[:, -2], o, c.L - 1)[:, c.K :], c.sigma
    ).sum((-1, -2))
    torch.testing.assert_close(full - q, last)
    zz = z.clone()
    zz[:, -1, c.K :] += 100
    torch.testing.assert_close(q, c.log_density(a, o, zz))
    assert not torch.allclose(q, c.log_density(a, o, z, "all_step_prefix_mask"))


@pytest.mark.parametrize("M", [1, 2, 4])
def test_identity_m1_and_prefix_gradients(M):
    a, old, o, c, z, _, g = fixture()
    o.requires_grad_()
    z.requires_grad_()
    adv = torch.randn(12, requires_grad=True)
    s, d = c.posterior(old, o, z, M, g)
    torch.testing.assert_close(
        s[:, :, :, : c.K], z[:, None, :, : c.K].expand(-1, s.shape[1], -1, -1, -1)
    )
    lr, _ = log_ratio_average(c, a, old, o, s)
    torch.testing.assert_close(lr, torch.zeros_like(lr))
    loss = ppo_loss(lr, adv)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in a.parameters())
    assert (
        all(p.grad is None for p in old.parameters())
        and z.grad is None
        and o.grad is None
        and adv.grad is None
        and not s.requires_grad
    )
    if M == 1:
        a.zero_grad()
        direct = ppo_loss(
            c.log_density(a, o, z) - c.log_density(old, o, z).detach(), adv
        )
        torch.testing.assert_close(loss, direct)


def test_M1_gradient_exact():
    a, old, o, c, z, _, g = fixture()
    adv = torch.randn(12)
    with torch.no_grad():
        next(a.parameters()).add_(0.001)
    s, _ = c.posterior(old, o, z, 1, g)
    l, _ = log_ratio_average(c, a, old, o, s)
    g1 = torch.autograd.grad(ppo_loss(l, adv), tuple(a.parameters()))
    g2 = torch.autograd.grad(
        ppo_loss(c.log_density(a, o, z) - c.log_density(old, o, z).detach(), adv),
        tuple(a.parameters()),
    )
    for x, y in zip(g1, g2):
        torch.testing.assert_close(x, y)


def test_reconstruction_roundtrip_rejection():
    a, old, o, c, z, _, g = fixture()
    # Exact repeat-state identity is tested in FP64; FP32 GEMM batch-size
    # rounding can amplify by sigma^-2 in an otherwise identical density.
    a, old, o, z = a.double(), old.double(), o.double(), z.double()
    xi = c.innovations(old, o, z)
    zz, ll = c.reconstruct(old, o, z, xi)
    torch.testing.assert_close(z, zz, rtol=1e-6, atol=2e-7)
    s, d = c.posterior(old, o, z, 4, g, force_reject=True)
    torch.testing.assert_close(s, z[:, None].expand_as(s))
    assert d["acceptance_rate"] == 0 and d["suffix_movement"] == 0
    with torch.no_grad():
        next(a.parameters()).add_(0.001)
    l, _ = log_ratio_average(c, a, old, o, s)
    l1, _ = log_ratio_average(c, a, old, o, z[:, None])
    torch.testing.assert_close(l, l1)


@pytest.mark.parametrize("L", [1, 4])
def test_KH_skip_and_L1_suffix(L):
    a, old, o, c, z, _, g = fixture(K=4, L=L)
    s, d = c.posterior(old, o, z, 4, g)
    assert s.shape[1] == 1
    torch.testing.assert_close(
        c.log_density(a, o, z), c.log_density(a, o, z, "full_joint_exact")
    )
    if L == 1:
        c = Chain(K=2, L=1)
        s, _ = c.posterior(old, o, z, 4, g)
        assert s.shape[1] == 4


@pytest.mark.parametrize("sign", [-1, 1])
def test_average_before_clip(sign):
    ell = torch.log(
        torch.tensor([[0.1, 2.1], [0.9, 1.3]], dtype=torch.float64, requires_grad=True)
    )
    adv = torch.tensor([sign, sign], dtype=torch.float64)
    lr = torch.logsumexp(ell, 1) - math.log(2)
    r = ell.exp().mean(1)
    expected = -torch.minimum(r * adv, r.clamp(0.8, 1.2) * adv).mean()
    torch.testing.assert_close(ppo_loss(lr, adv), expected)
    assert not torch.allclose(r, ell.mean(1).exp())


class Fake:
    def __init__(self, ending):
        self.n = 0
        self.ending = ending

    def step(self, a):
        self.n += 1
        return (
            self.n,
            float(self.n),
            self.ending == "terminated" and self.n == 2,
            self.ending == "truncated" and self.n == 2,
            {},
        )


@pytest.mark.parametrize("ending", ["terminated", "truncated"])
def test_chunk_and_gae(ending):
    e = Fake(ending)
    r = execute_chunk(e, [0] * 4, 4, gamma=0.9)
    assert r.kappa == 2 and e.n == 2 and r.reward == pytest.approx(1 + 0.9 * 2)
    adv, ret = gae(
        torch.tensor([r.reward]),
        torch.tensor([1.0]),
        torch.tensor([5.0]),
        torch.tensor([2]),
        torch.tensor([float(r.terminated)]),
        torch.tensor([float(r.truncated)]),
        gamma=0.9,
    )
    assert ret.item() == pytest.approx(
        r.reward + (0 if ending == "terminated" else 0.9**2 * 5), abs=1e-6
    )


def test_pcn_stationarity_linear_conditional_including_V0():
    class Coupled(torch.nn.Module):
        H = 2
        action_dim = 1

        def forward(self, z, t, obs):
            return 0.5 * z.flip(1)

    torch.manual_seed(71)
    torch.set_num_threads(4)
    B = 30000
    actor = Coupled()
    obs = torch.zeros(B, 1)
    g = torch.Generator().manual_seed(99)
    c = Chain(K=1, L=1, sigma=0.8)
    z, _ = c.sample(actor, obs, g)
    s, d = c.posterior(actor, obs, z, 4, g, rho=0.4)
    y = z[:, 1, 0, 0] - z[:, 0, 0, 0]
    mu = 0.5 / (0.25 + 0.64) * y
    var = 0.64 / (0.25 + 0.64)
    for j in range(4):
        r = s[:, j, 0, 1, 0] - mu
        assert abs(r.mean().item()) < 0.02
        assert abs(r.var().item() - var) < 0.03
    assert 0 < d["acceptance_rate"] < 1 and d["suffix_movement"] > 0


def test_fixed_physical_trace_directional_gradient():
    class Linear(torch.nn.Module):
        H = 2
        action_dim = 1

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.13, dtype=torch.float64))

        def forward(self, z, t, obs):
            return self.weight * z.flip(1)

    torch.manual_seed(91)
    new = Linear()
    old = copy.deepcopy(new).requires_grad_(False)
    chain = Chain(L=2, K=1, sigma=0.8)
    obs = torch.zeros(16, 1)
    gen = torch.Generator().manual_seed(18)
    trace, _ = chain.sample(old, obs, gen)
    # Use FP64 physical samples for an independent finite-difference check.
    trace = trace.double()
    states, _ = chain.posterior(old, obs, trace, 4, gen)
    adv = torch.linspace(-1, 1, 16)

    def objective():
        lr, _ = log_ratio_average(chain, new, old, obs, states)
        return ppo_loss(lr, adv)

    loss = objective()
    analytic = torch.autograd.grad(loss, new.weight)[0].item()
    eps = 1e-5
    with torch.no_grad():
        new.weight.add_(eps)
        positive = objective().item()
        new.weight.sub_(2 * eps)
        negative = objective().item()
        new.weight.add_(eps)
    assert analytic == pytest.approx(
        (positive - negative) / (2 * eps), rel=1e-6, abs=1e-8
    )
