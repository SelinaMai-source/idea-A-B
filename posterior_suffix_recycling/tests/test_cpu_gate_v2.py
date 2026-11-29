"""Regress scoring boundaries and every completed-cache identity dimension."""

from dataclasses import replace

import pytest
import torch

from psr.cpu_gate.common import digest
from psr.cpu_gate.learn import actor
from psr.models.flow import Critic
from psr.utils import json_write
from psr.cpu_gate_v2.components import effect_logp
from psr.cpu_gate_v2.runner import C, Run, fingerprint, read_valid


def test_completed_v2_fingerprint_rejects_alternate_experiment(tmp_path):
    spec = Run("T1", "prior_pool_M4", 32001, 0.0003, "linear", "test", "B", 8192)
    net, critic = actor("T1"), Critic(4, hidden_dims=(64, 64))

    def key(candidate=spec, **changes):
        return digest(fingerprint(candidate, net, critic, None, **changes))

    path = tmp_path / "completed.json"
    saved = {"fingerprint": key(), "status": "COMPLETE"}
    json_write(path, saved)
    assert read_valid(path, key()) == saved
    variants = [
        key(replace(spec, schedule="constant")),
        key(replace(spec, component={"kind": "pool", "M": 8})),
        key(replace(spec, eval_seed=62002)),
        key(replace(spec, lr=0.001)),
        key(source="different"),
        key(protocol=dict(C, epochs=3)),
    ]
    for new_key in variants:
        assert new_key != saved["fingerprint"]
        with pytest.raises(ValueError, match="completed fingerprint mismatch"):
            read_valid(path, new_key)


@pytest.mark.parametrize("value", [-12.0, -0.5, 0.0, 0.5, 12.0])
def test_effect_bins_normalize_and_differentiate(value):
    mu = torch.tensor(value, dtype=torch.double, requires_grad=True)
    lp = effect_logp("T2", torch.tensor([-1.0, 0.0, 1.0]), mu, 0.05)
    torch.testing.assert_close(lp.exp().sum(), torch.ones((), dtype=torch.double))
    (derivative,) = torch.autograd.grad(lp.sum(), mu)
    assert torch.isfinite(lp).all() and torch.isfinite(derivative)
