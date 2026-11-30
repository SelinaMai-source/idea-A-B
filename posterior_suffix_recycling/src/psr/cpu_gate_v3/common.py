"""Independent CPU v3 experiment paths and configuration."""

import json
from time import perf_counter

import torch

from psr.cpu_gate.common import digest, write_csv
from psr.utils import ROOT, json_write

OUT = ROOT / "results/cpu_gate_v3"
CKPT = ROOT / "checkpoints/cpu_gate_v3"
REPORT = ROOT / "reports/cpu_gate_v3"
CONFIG = ROOT / "configs/cpu_gate_v3/protocol.json"
C = json.loads(CONFIG.read_text())


def rng(seed):
    return torch.Generator().manual_seed(seed)


def cpu():
    torch.set_num_threads(C["threads"])
    torch.set_num_interop_threads(1)


def write(name, value):
    json_write(OUT / name, value)


def read(name):
    return json.loads((OUT / name).read_text())


def csv_save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / name, rows)


def elapsed(start):
    return perf_counter() - start


def validate_lock(lock):
    expected = digest(
        {key: value for key, value in lock.items() if key != "lock_sha256"}
    )
    if lock["lock_sha256"] != expected:
        raise ValueError("Protocol lock digest mismatch")
