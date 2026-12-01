from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import platform
import sys
from importlib.metadata import version

import torch

from psr.cpu_gate.common import digest, write_csv
from psr.cpu_gate_v3.runner import Run, source as inherited_source
from psr.utils import ROOT, sha256

NAME = "cpu_gate_v3_1"
CONFIG = ROOT / "configs" / NAME / "protocol.json"
C = json.loads(CONFIG.read_text())
OUT = ROOT / "results" / NAME
REPORT = ROOT / "reports" / NAME
CKPT = ROOT / "checkpoints" / NAME
CACHE = ROOT / "cache" / NAME
A1, A2, A3 = "joint_KL_M1", "joint_KL_M4", "posterior_bound_M4"
TERMINAL, GLOBAL, E, FPO = (
    "terminal_only_exact",
    "global_1",
    "shared_rank8",
    "fpo_adapted",
)
A_METHODS = (A1, A2, A3)
E_METHODS = (TERMINAL, GLOBAL, E, FPO)
PAPER = {"T1": "flowdppo_adapted", "T2": FPO}


@dataclass(frozen=True)
class Trial(Run):
    critic_protocol: str = "ppo_aligned"

    @property
    def key(self):
        return f"{self.stage}-{self.task}-{self.method}-{self.seed}-{self.lr:g}-{self.radius:g}-{self.critic_protocol}"


def cpu():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def rng(seed):
    return torch.Generator().manual_seed(seed)


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def write(name, data):
    atomic_json(OUT / name, data)


def read(name):
    return json.loads((OUT / name).read_text())


def csv(name, rows):
    write_csv(OUT / name, rows)


@lru_cache(maxsize=None)
def source(task):
    here = Path(__file__).parent
    files = [here / name for name in ("common.py", "runner.py", "neural.py")]
    if task == "Pendulum-v1":
        files.append(here / "pendulum.py")
    if task.startswith("Linear"):
        files.append(here / "mechanism.py")
    return digest(
        {
            "inherited": inherited_source(task),
            "local": {p.name: sha256(p) for p in files},
            "config": sha256(CONFIG),
        }
    )


@lru_cache(maxsize=1)
def machine():
    return dict(
        platform=platform.platform(),
        processor=platform.processor(),
        python=sys.version.split()[0],
        torch_threads=torch.get_num_threads(),
        versions={n: version(n) for n in ("torch", "numpy", "gymnasium", "scipy")},
    )
