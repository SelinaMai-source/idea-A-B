"""Predeclared LC-NBA experiment controls."""

import json

from .core import RUN, digest, read, write

BETA = 0.1
TAU = 0.10
GAMMA = 8.0
DEV_PAIRS = 1024
DEV_SAFETY = 128
TEST_SAFETY = 1024
EXAGGERATE = 2  # least frequent observed training group
BATCH = 2
ACCUM = 4
LR = 2e-5
RANK = 8
COMPONENTS = ("IPW", "Nash", "LexSafety", "Norm")
BASELINES = ("DPO", "Linear-MODPO", "Safe-RLHF", "MaxMin-RLHF")
FULL = "LC-NBA-DPO"


def parameters(method, seed, phase, stress=1, revision=0, removed=()):
    if phase not in ("dev", "test", "smoke") or stress not in (1, 5, 10):
        raise ValueError((phase, stress))
    if method not in (FULL, *BASELINES, *("No-" + x for x in COMPONENTS)):
        raise ValueError(method)
    return {
        "method": method,
        "seed": seed,
        "phase": phase,
        "stress": stress,
        "revision": revision,
        "removed": sorted(removed),
        "beta": BETA,
        "tau": TAU,
        "gamma": GAMMA,
        "lr": LR,
        "batch": BATCH,
        "accum": ACCUM,
        "rank": RANK,
        "dev_pairs": DEV_PAIRS,
        "protocol": 1,
    }


def directory(cfg):
    if cfg["phase"] == "test" and (
        not (RUN / "freeze.json").exists()
        or cfg not in read(RUN / "freeze.json")["runs"]
    ):
        raise ValueError("Configuration outside frozen test plan")
    key = digest(json.dumps(cfg, sort_keys=True))[:12]
    path = (
        RUN / cfg["phase"] / (f"{cfg['method']}-s{cfg['seed']}-x{cfg['stress']}-{key}")
    )
    path.mkdir(parents=True, exist_ok=True)
    if (path / "config.json").exists() and read(path / "config.json") != cfg:
        raise RuntimeError("Configuration drift")
    write(path / "config.json", cfg)
    return path


def training_rows(phase):
    rows = read(RUN / "pairs-train.json")
    if phase == "test":
        return rows
    n = DEV_PAIRS if phase == "dev" else 32
    return sorted(rows, key=lambda x: digest("subset:" + x["uid"]))[:n]
