"""Per-seed, machine-local state. Persist only aggregate outcomes in the repository."""

import random
from dataclasses import dataclass

import numpy as np

from realv2.core import LAB, digest, read, write


def seed_all(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def save(path, obj):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def restore(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def average(items):
    items = list(items)
    if not items or any(set(x) != set(items[0]) for x in items):
        raise ValueError("Empty or incomplete metric panel")
    result = {k: float(np.mean([r[k] for r in items])) for k in items[0]}
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Nonfinite metric")
    return result


@dataclass(frozen=True)
class Job:
    stage: str
    phase: str
    seed: int
    rev: int
    removed: tuple
    key: str

    @property
    def testing(self):
        return self.phase == "test"

    @property
    def base(self):
        return LAB / "runs" / self.stage

    @property
    def folder(self):
        return (
            self.base
            / self.key
            / self.phase
            / f"r{self.rev}-{'-'.join(self.removed) or 'full'}"
            / str(self.seed)
        )

    def event(self, name):
        item = {
            "stage": self.stage,
            "split": self.phase,
            "seed": self.seed,
            "revision": self.rev,
            "removed": self.removed,
            "task": name,
            "key": self.key,
        }
        write(self.base / f"progress-{self.seed}.json", item)
        print(item, flush=True)

    def cached(self, label, fn):
        path = self.folder / (label + ".json")
        if not path.exists():
            self.event(label)
            write(path, fn())
        return read(path)

    def rng(self, label):
        return int(digest(f"{self.phase}/{self.seed}/{label}")[:8], 16)
