"""Configuration and artifact paths for the CPU gate."""

import csv
import hashlib
import json
import resource
from psr.utils import ROOT, json_write

OUT = ROOT / "results/cpu_gate_v1"
REPORT = ROOT / "reports/cpu_gate_v1"
CONFIG = ROOT / "configs/cpu_gate_v1/protocol.json"
C = json.loads(CONFIG.read_text())
CKPT = ROOT / "checkpoints/cpu_gate_v1"
TERMINAL = "terminal_only_exact"
FULL = "full_joint_exact"
ORIGINAL = "global_0.15"
PAPERS = ["dppo_adapted", "reinflow_adapted", "fpo_adapted"]
BASE = [TERMINAL, ORIGINAL, *PAPERS]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rss_mb():
    # Darwin reports bytes, Linux KiB.
    import sys

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def read(name):
    return json.loads((OUT / name).read_text())


def write(name, data):
    json_write(OUT / name, data)
