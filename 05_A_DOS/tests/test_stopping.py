from importlib import import_module
import numpy as np
import torch

m = import_module("05_A_DOS.method")


def test_snell():
    rewards = torch.tensor([[0.0, 2.0], [1.0, 3.0]])
    transition = torch.full((1, 2, 2), 0.5)
    v = m.snell(rewards, transition, 0.9, 0.1)
    assert torch.allclose(v[0], torch.tensor([1.7, 2.0]))


def test_dual():
    dual = import_module("05_A_DOS.env_data").dual
    rewards = np.array([[0.0, 1.0], [0.0, 3.0]])
    assert dual(rewards, np.array([[0.0, -1.0], [0.0, 1.0]])) == 2.0
