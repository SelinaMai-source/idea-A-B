from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json
import platform
from importlib.metadata import version

import torch

from psr.utils import ROOT, sha256
from psr.cpu_gate.common import digest

ROOT_CODE = Path(__file__).parent
CONFIG = ROOT / "configs/core_v4/protocol.json"
C = json.loads(CONFIG.read_text())
OUT = ROOT / "results/core_v4"
REPORT = ROOT / "reports/core_v4"
CKPT = ROOT / "checkpoints/core_v4"
ROUTES = ("transport_ratio", "interruption_probe", "bundle_replay")


@dataclass(frozen=True)
class Run:
    route: str
    phase: str
    scene: str
    method: str
    seed: int
    budget: int
    seconds: float = 0.0
    fixed_k: int = 0

    @property
    def key(self):
        return f"{self.route}-{self.phase}-{self.scene}-{self.method}-{self.seed}"

    @property
    def train_seed(self):
        return (
            self.seed + C["phase_offsets"][self.phase] + C["route_offsets"][self.route]
        )

    @property
    def eval_seed(self):
        return C["evaluation_offsets"][self.phase] + C["route_offsets"][self.route]


def cpu():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def rng(seed):
    return torch.Generator().manual_seed(seed)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=1)
def source():
    dependencies = [
        CONFIG,
        ROOT / "uv.lock",
        *(ROOT_CODE.glob("*.py")),
        *(ROOT / "src/psr/cpu_gate_v3_1").glob("*.py"),
        *(ROOT / "src/psr/cpu_gate_v3").glob("*.py"),
        *(ROOT / "src/psr/cpu_gate").glob("*.py"),
        ROOT / "src/psr/samplers/strict.py",
        ROOT / "src/psr/models/flow.py",
        ROOT / "src/psr/cpu_gate_v2/components.py",
        *(ROOT / "src/psr/algorithms").glob("*.py"),
    ]
    return digest(
        {
            str(p.relative_to(ROOT)): sha256(p)
            for p in dependencies
            if p.name != "report.py"
        }
    )


@lru_cache(maxsize=1)
def dispatch_repair():
    path = OUT / "dispatch_repair_lock.json"
    if not path.exists():
        return None
    repair = load(path)
    if repair["sha256"] != digest({k: v for k, v in repair.items() if k != "sha256"}):
        raise ValueError("Dispatch repair digest mismatch")
    if (
        repair["after"] != source()
        or repair["confirmation_sha256"]
        != load(OUT / "confirmation_lock.json")["sha256"]
    ):
        raise ValueError(
            "Dispatch repair no longer matches actual source or frozen confirmation"
        )
    return repair


def allowed_lock_source(fingerprint):
    if fingerprint == source():
        return True
    repair = dispatch_repair()
    return repair is not None and fingerprint == repair["before"]


def accepted_run_sources(spec):
    repair = dispatch_repair()
    if repair and (spec.route != repair["route"] or spec.phase not in repair["phases"]):
        return (source(), repair["before"])
    return (source(),)


def machine():
    return {
        "platform": platform.platform(),
        "cpu_threads": torch.get_num_threads(),
        "versions": {p: version(p) for p in ("torch", "numpy", "scipy", "gymnasium")},
    }
