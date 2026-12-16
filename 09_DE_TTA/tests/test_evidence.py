import torch
from importlib import import_module

m = import_module("09_DE_TTA.method")


def test_dirichlet():
    a = torch.ones(1, 2, dtype=torch.double, requires_grad=True)
    ale, epi = m.uncertainty(a)
    assert (
        abs(ale.item() - 0.5) < 1e-10
        and abs((ale + epi).item() - 0.69314718056) < 1e-10
    )
    assert torch.autograd.gradcheck(m.uncertainty, (a,))
    assert torch.equal(m.filter_alpha(a, 2 * a, 0.5, True), 2 * a)
    assert torch.allclose(m.filter_alpha(a, 2 * a, 0.5, False), 1.5 * a)


def test_ambiguous_freeze():
    env = import_module("09_DE_TTA.env_data")
    head = env.Evidence(4)
    x = torch.eye(4)
    a = torch.ones(10, 7) * 1e5
    d = dict(
        x=x,
        y=torch.arange(4),
        group=[0] * 4,
        model=head,
        fisher=[torch.ones(4)] * 2,
        alpha=a,
    )
    c = dict(batch=2, ale_q=0.6, gamma=0.5, adapt_lr=1e-4, anchor=1.0)
    d["alpha"] = torch.ones(10, 7) * 1.00001
    assert m.run(d, c, False, False)["updates"] == 0
