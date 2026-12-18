"""Immutable split receipts and restartable stage execution."""

import importlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from realv2.core import ROOT, digest, read, write
from realv2.inference import holm, paired
from suite3.base import hashfile
from suite3.publish import cluster

BASE = Path(os.environ.get("V4", ROOT.parent / "v4"))
DIRS = {
    "03": "03_NG_CVaR_SI",
    "05": "05_A_DOS",
    "10": "10_LC_NBA",
    "08": "08_DR_CR",
    "11": "11_CERT_RSI",
    "12": "12_COEVOL_VERIF",
    "13": "13_META_EXP_RSI",
    "14": "14_REGIME_RSI",
    "15": "15_MICRO_SKILL_RSI",
}
DEV = 17


def config_path(stage):
    return (
        ROOT / DIRS[stage] / ("config.yaml" if int(stage) >= 11 else "config_v4.yaml")
    )


def config(stage):
    d = yaml.safe_load(config_path(stage).read_text())
    if d["stage"] != stage:
        raise ValueError("configuration mismatch")
    return d


def fingerprint(stage):
    paths = [
        config_path(stage),
        ROOT / "env_v4.sh",
        ROOT / "env_v3.sh",
        ROOT / "10_LC_NBA/config.yaml",
        ROOT / "run_v4.sh",
    ]
    for sub in ["suite3", "suite4", "realv2", "realv2/panel", "10_LC_NBA", DIRS[stage]]:
        paths.extend((ROOT / sub).glob("*.py"))
    return {str(p.relative_to(ROOT)): hashfile(p) for p in sorted(set(paths))}


def key_for(stage):
    return digest(json.dumps(fingerprint(stage), sort_keys=True))[:16]


def uid(*parts):
    return int(digest(json.dumps(parts))[:8], 16)


def plain(obj):
    return json.loads(json.dumps(obj, default=lambda x: x.tolist(), allow_nan=False))


def mean(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


@dataclass(frozen=True)
class Job:
    stage: str
    run: Path
    seed: int
    rev: int
    spec: dict

    @property
    def split(self):
        return "dev" if self.seed == DEV else "test"

    @property
    def folder(self):
        return self.run / self.split / str(self.seed) / str(self.rev)

    @property
    def common(self):
        return self.run / self.split / str(self.seed) / "shared"

    @property
    def k(self):
        return self.spec["generations"][self.split]

    def rng(self, *labels):
        return uid(self.stage, self.split, self.seed, *labels)

    def cached(self, file, fn):
        if not file.exists():
            write(file, plain(fn()))
        return read(file)


def failure(spec, r):
    if r.get("blocked"):
        return r["blocked"]
    methods = [spec["full"], *spec["controls"], *spec["ablations"]]
    if set(r["scores"]) != set(methods):
        raise ValueError("method panel incomplete")
    if not set(spec["mechanisms"]) <= r["active"].keys():
        raise ValueError("missing mechanism")
    reasons = [
        name + " inactive" for name in spec["mechanisms"] if not r["active"][name]
    ]
    for m in methods:
        for k in spec["metrics"]:
            if not np.isfinite(r["scores"][m][k]):
                raise ValueError("nonfinite data")
    for m in spec["ablations"]:
        for k in spec["gate_metrics"]:
            if (
                spec["metrics"][k] * (r["scores"][spec["full"]][k] - r["scores"][m][k])
                < 0
            ):
                reasons.append(m + " exceeds full on " + k)
    return reasons + r.get("constraints", [])


def freeze(run, spec, dev):
    if (
        dev.get("revision") not in range(3)
        or dev.get("reason") != spec["revisions"][dev["revision"]]
    ):
        raise ValueError("unregistered setting")
    if dev.get("seed") != DEV or dev.get("failed") or failure(spec, dev):
        raise ValueError("no smoke approval")
    f = run / f"dev-{dev['revision']}.json"
    if read(f) != dev:
        raise ValueError("receipt mismatch")
    value = {
        "dev": hashfile(f),
        "version": run.name,
        "revision": dev["revision"],
        "seeds": spec["seeds"],
    }
    dest = run / "freeze.json"
    if dest.exists() and read(dest) != value:
        raise RuntimeError("locked configuration changed")
    if not dest.exists():
        write(dest, value)


def authorize(job):
    if job.split == "dev":
        if (job.run / "freeze.json").exists():
            raise ValueError("frozen")
        return
    lock = read(job.run / "freeze.json")
    if job.seed not in lock["seeds"] or job.rev != lock["revision"]:
        raise ValueError("split mismatch")
    freeze(job.run, job.spec, read(job.run / f"dev-{job.rev}.json"))


def result(scores, active, details, *, constraints=None, units=None):
    return plain(
        {
            "scores": scores,
            "active": active,
            "details": details,
            "constraints": constraints or [],
            "units": units or {},
        }
    )


def infer(spec, rows):
    full = spec["full"]
    stats = {}
    tests = []
    for metric, sign in spec["metrics"].items():
        vectors = {
            m: np.array([r["scores"][m][metric] for r in rows])
            for m in rows[0]["scores"]
        }
        if not vectors:
            continue
        best = max(spec["controls"], key=lambda m: sign * np.mean(vectors[m]))
        means = {
            m: {
                "mean": float(np.mean(v)),
                "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            }
            for m, v in vectors.items()
        }
        comparisons = {}
        if len(rows) > 1:
            for m, v in vectors.items():
                if m == full:
                    continue
                if len(spec["seeds"]) == 3:
                    blocks = [r["units"][metric] for r in rows]
                    if not all(b["ids"] == blocks[0]["ids"] for b in blocks):
                        raise ValueError("unmatched clusters")
                    t = cluster(
                        [b[full] for b in blocks],
                        [b[m] for b in blocks],
                        blocks[0]["ids"],
                    )
                    if abs(t["difference"] - float(np.mean(vectors[full] - v))) > 1e-7:
                        raise ValueError("inconsistent cluster weights")
                else:
                    t = paired(vectors[full] - v)
                comparisons[m] = t
                tests.append(t)
        stats[metric] = {"best": best, "means": means, "contrasts": comparisons}
    for t, p in zip(tests, holm([x["p"] for x in tests]), strict=True):
        t["holm_p"] = p
    return stats


def run_stage(stage):
    from .handoff import require

    require(stage)
    spec = config(stage)
    run = BASE / "runs" / stage / key_for(stage)
    alg = importlib.import_module("suite4." + spec["module"])
    if (run / "result.json").exists():
        d = read(run / "result.json")
        if d["source"] != fingerprint(stage) or d["spec"] != spec:
            raise RuntimeError("result mismatch")
        if d["test"]:
            freeze(run, spec, read(run / f"dev-{d['dev'][-1]['revision']}.json"))
        return d
    write(run / "source.json", fingerprint(stage))

    def run_one(seed, rev):
        j = Job(stage, run, seed, rev, spec)
        file = run / (f"dev-{rev}.json" if seed == DEV else f"test-{seed}.json")
        if seed != DEV:
            authorize(j)
        if not file.exists():
            if seed == DEV:
                authorize(j)
            print("start", stage, run.name, seed, rev, flush=True)
            row = alg.panel(j)
            row.update(
                seed=seed,
                revision=rev,
                failed=failure(spec, row),
                reason=spec["revisions"][rev],
            )
            write(file, row)
        row = read(file)
        if (
            row["reason"] != spec["revisions"][rev]
            or row["failed"] != failure(spec, row)
            or row["revision"] != rev
            or row["seed"] != seed
        ):
            raise ValueError("decision changed")
        return row

    dev = []
    test = []
    for rev in range(3):
        row = run_one(DEV, rev)
        dev.append(row)
        print(stage, "dev", rev, row["failed"], flush=True)
        if row.get("blocked") or not row["failed"]:
            break
    if not row["failed"]:
        freeze(run, spec, row)
        for seed in spec["seeds"]:
            test.append(run_one(seed, rev))
    if read(run / "source.json") != fingerprint(stage):
        raise RuntimeError("source drift")
    stats = infer(spec, test or [row])
    for entry in dev + test:
        entry.pop("units", None)
    outcome = {
        "spec": spec,
        "dev": dev,
        "test": test,
        "statistics": stats,
        "key": run.name,
        "source": read(run / "source.json"),
        "test_locked": not test,
    }
    if test:
        errors = [e for x in test for e in x["constraints"]]
        active = {k: all(x["active"][k] for x in test) for k in spec["mechanisms"]}
        outcome["failed"] = failure(
            spec,
            {
                "scores": {
                    m: mean([x["scores"][m] for x in test]) for m in row["scores"]
                },
                "active": active,
                "constraints": sorted(set(errors)),
            },
        )
    else:
        outcome["failed"] = row["failed"]
    write(run / "result.json", outcome)
    return read(run / "result.json")
