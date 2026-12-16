"""Interrupted vs uninterrupted runs of a small stateful CPU fixture, not a benchmark."""

import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from embodied_shared.v1.cifar_resume import BatchCheckpoint


class AdaptiveNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.student = torch.nn.Linear(3, 2)
        self.teacher = torch.nn.Linear(3, 2)
        self.anchor = torch.nn.Linear(3, 2)
        self.optimizer = torch.optim.Adam(self.student.parameters(), lr=0.01)
        self.calls = 0

    @torch.enable_grad()
    def forward(self, x):
        self.calls += 1
        noise = torch.rand_like(x) + random.random() + float(np.random.rand())
        result = self.student(x + noise)
        loss = (result - self.teacher(x).detach()).square().mean()
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        with torch.no_grad():
            self.teacher.weight.mul_(0.9).add_(self.student.weight, alpha=0.1)
        return result + self.anchor(x)


def calculate(net, x, y, batch_size):
    with torch.no_grad():
        outputs = torch.cat([net(chunk) for chunk in x.split(batch_size)])
    return (outputs.argmax(1) == y).float().mean().item()


def exercise(directory, measure):
    def initialize(s):
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        return AdaptiveNet()

    x = torch.arange(60, dtype=torch.float32).reshape(20, 3) / 60
    y = torch.arange(20) % 2
    expected = initialize(73)
    uninterrupted = measure(expected, x, y, 2)
    reference = [torch.rand(1).item(), random.random(), float(np.random.rand())]
    first = initialize(73)
    path = directory / "local.pt"
    witness = BatchCheckpoint(path, "data-A", interval=4)
    witness.wrap(measure)(first, x[:12], y[:12], 2)
    assert witness.position == 6 and first.calls == 6
    try:
        BatchCheckpoint(path, "data-B", 4)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid checkpoint accepted")
    restarted = initialize(999)
    recovered = BatchCheckpoint(path, "data-A", 4)
    assert len(recovered.outputs) == 4
    actual = recovered.wrap(measure)(restarted, x, y, 2)
    assert actual == uninterrupted
    assert restarted.calls == 6 and recovered.position == 10
    for k, v in restarted.state_dict().items():
        assert torch.equal(v, expected.state_dict()[k]), k
    for k, v in restarted.optimizer.state_dict()["state"].items():
        for field, value in v.items():
            original = expected.optimizer.state_dict()["state"][k][field]
            assert (
                torch.equal(value, original)
                if torch.is_tensor(value)
                else value == original
            )
    assert reference == [torch.rand(1).item(), random.random(), float(np.random.rand())]


def test_vision_interruption(tmp_path):
    exercise(tmp_path, calculate)


if __name__ == "__main__":
    from robustbench.utils import clean_accuracy

    assert not torch.cuda.is_available()
    with TemporaryDirectory(dir=os.environ["TMPDIR"]) as d:
        exercise(Path(d), clean_accuracy)
    print("Official accuracy replay matches on CPU", torch.__version__)
