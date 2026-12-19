"""Four fixed experiments sharing the v4 seed engine and independent v5 receipts."""

import importlib
import json
import math

import numpy as np
import yaml

from realv2.inference import holm
from suite4.core import DEV, Job, authorize, failure, freeze, infer, plain

from .relay import ORDER, ROOT, STORE, guard, read, sha, write

TEST_SEEDS = [42, 123, 2026, 777, 999]
MODULES = {"03": "shield", "10": "alignment", "11": "certify", "05": "cate"}


def config(stage):
    spec = yaml.safe_load((ROOT / ORDER[stage] / "config_v5.yaml").read_text())
    if spec["stage"] != stage or spec["module"] != MODULES[stage]:
        raise ValueError("module mismatch")
    names = methods(spec)
    if len(names) != len(set(names)) or not spec["controls"] or not spec["ablations"]:
        raise ValueError("method registration")
    if spec["seeds"] != (TEST_SEEDS[:3] if stage == "10" else TEST_SEEDS):
        raise ValueError("locked seed panel")
    if (
        len(spec["revisions"]) != 3
        or not spec["mechanisms"]
        or not spec["gate_metrics"]
        or not set(spec["gate_metrics"]) <= spec["metrics"].keys()
        or spec["primary"] not in spec["gate_metrics"]
        or any(
            sign not in (-1, 1) for sign in target_spec(spec, True)["metrics"].values()
        )
    ):
        raise ValueError("invalid registration")
    return spec


def methods(spec):
    return [spec["full"], *spec["controls"], *spec["ablations"]]


def target_spec(spec, locked):
    if not locked:
        return spec
    return {**spec, "metrics": {**spec["metrics"], **spec.get("test_metrics", {})}}


def sources(stage):
    files = [
        ROOT / ORDER[stage] / "config_v5.yaml",
        ROOT / "env_v5.sh",
        ROOT / "run_v5.sh",
        ROOT / "10_LC_NBA/config.yaml",
        ROOT / ORDER[stage] / "results/metrics_v4.json",
    ]
    for p in (
        "realv2",
        "realv2/panel",
        "suite3",
        "suite4",
        "suite5",
        "10_LC_NBA",
        ORDER[stage],
    ):
        files.extend((ROOT / p).glob("*.py"))
    return {str(path.relative_to(ROOT)): sha(path) for path in sorted(set(files))}


def source_id(src):
    from hashlib import sha256

    return sha256(json.dumps(src, sort_keys=True).encode()).hexdigest()[:20]


def decide(spec, row, locked):
    if row.get("blocked"):
        if locked or row.get("scores"):
            raise ValueError("unexpected blocked evaluation")
        return list(row["blocked"])
    view = target_spec(spec, locked)
    errors = failure(view, row)
    if any(
        type(row["active"][k]) is not bool and row["active"][k] not in (0, 1)
        for k in view["mechanisms"]
    ):
        raise ValueError("invalid mechanism flag")
    if locked and spec["stage"] == "10":
        for key in view["metrics"]:
            b = row["units"][key]
            if len(set(b["ids"])) < 2:
                raise ValueError("insufficient independent clusters")
            for name in methods(view):
                arr = np.asarray(b[name], float)
                if (
                    arr.shape != (len(b["ids"]),)
                    or not np.isfinite(arr).all()
                    or not math.isclose(
                        float(arr.mean()), row["scores"][name][key], abs_tol=1e-7
                    )
                ):
                    raise ValueError(f"inconsistent paired observations on {key}")
    return errors


def run_one(job, panel):
    dev = job.split == "dev"
    filename = job.run / (f"dev-{job.rev}.json" if dev else f"test-{job.seed}.json")
    if not dev or not filename.exists():
        authorize(job)
    stamp = {
        "seed": job.seed,
        "revision": job.rev,
        "reason": job.spec["revisions"][job.rev],
    }
    if not filename.exists():
        print(
            "start", job.stage, job.run.name, job.split, job.seed, job.rev, flush=True
        )
        row = plain(panel(job))
        row.update(stamp, failed=decide(job.spec, row, not dev))
        write(filename, row)
    row = read(filename)
    if any(row[k] != v for k, v in stamp.items()) or row["failed"] != decide(
        job.spec, row, not dev
    ):
        raise ValueError("stored decision disagrees with registered checks")
    return row


def process(spec, path, panel, src):
    # Called by the guarded worker or temporary offline tests.
    index = path / "source.json"
    if index.exists() and read(index) != src:
        raise ValueError("input drift")
    if not index.exists():
        write(index, src)
    dev = []
    stage = spec["stage"]
    for rev in range(3):
        row = run_one(Job(stage, path, DEV, rev, spec), panel)
        dev.append(row)
        print("dev", stage, rev, row["failed"], flush=True)
        write(
            path / "decisions.json",
            [{k: r[k] for k in ("revision", "reason", "failed")} for r in dev],
        )
        if not row["failed"] or (row.get("blocked") and not row.get("retryable")):
            break
    tests = []
    if not row["failed"]:
        freeze(path, spec, dev[-1])
        for seed in spec["seeds"]:
            tests.append(run_one(Job(stage, path, seed, rev, spec), panel))
    elif (path / "freeze.json").exists() or any(path.glob("test-*.json")):
        raise RuntimeError("unexpected locked files after failed smoke check")
    view = target_spec(spec, bool(tests))
    stats = infer(view, tests or [row]) if not row.get("blocked") else {}
    # A reversal in any test seed is reported even when its pooled mean is positive.
    failed = (
        [f"Seed {r['seed']} • {msg}" for r in tests for msg in r["failed"]]
        if tests
        else row["failed"]
    )
    for r in dev + tests:
        r.pop("units", None)
    return plain(
        {
            "spec": spec,
            "key": path.name,
            "source": src,
            "dev": dev,
            "test": tests,
            "test_locked": not tests,
            "failed": failed,
            "statistics": stats,
            "freeze": read(path / "freeze.json") if tests else None,
        }
    )


def execute(stage):
    guard(stage)
    spec = config(stage)
    src = sources(stage)
    run = STORE / "runs" / stage / source_id(src)
    alg = importlib.import_module("suite5." + spec["module"])
    result = process(spec, run, alg.panel, src)
    if sources(stage) != src:
        raise RuntimeError("source drift while executing")
    write(run / "result.json", result)
    return result


def validate(d, local=False):
    """Recompute statistics from seed rows. User-level vectors stay on the host."""
    spec = d["spec"]
    dev, test = d["dev"], d["test"]
    if not 1 <= len(dev) <= 3 or bool(test) == d["test_locked"]:
        raise ValueError("invalid decision path")
    if d["key"] != source_id(d["source"]):
        raise ValueError("source key mismatch")
    if bool(test) != bool(d["freeze"]) or bool(test) == bool(dev[-1]["failed"]):
        raise ValueError("lock disagrees with decision")
    if [t["seed"] for t in test] != (spec["seeds"] if test else []):
        raise ValueError("test seeds changed")
    for i, r in enumerate(dev):
        if (
            r["seed"] != DEV
            or r["revision"] != i
            or r["reason"] != spec["revisions"][i]
            or r["failed"] != decide(spec, r, False)
        ):
            raise ValueError("invalid development evidence")
        if i < len(dev) - 1 and (
            not r["failed"] or (r.get("blocked") and not r.get("retryable"))
        ):
            raise ValueError("invalid revision")
    if (
        len(dev) < 3
        and dev[-1]["failed"]
        and (not dev[-1].get("blocked") or dev[-1].get("retryable"))
    ):
        raise ValueError("missing development revision")
    view = target_spec(spec, bool(test))
    if test and (
        d["freeze"]["revision"] != len(dev) - 1
        or d["freeze"]["seeds"] != spec["seeds"]
        or d["freeze"]["version"] != d["key"]
    ):
        raise ValueError("invalid freeze")
    for r in test:
        if (
            r["revision"] != len(dev) - 1
            or r["reason"] != dev[-1]["reason"]
            or r["failed"] != failure(view, r)
        ):
            raise ValueError("test record drift")
    expected_failures = (
        [f"Seed {r['seed']} • {msg}" for r in test for msg in r["failed"]]
        if test
        else dev[-1]["failed"]
    )
    if expected_failures != d["failed"]:
        raise ValueError("verdict drift")
    rows = test or [dev[-1]]
    if local:
        path = STORE / "runs" / spec["stage"] / d["key"]
        if d["source"] != sources(spec["stage"]) or config(spec["stage"]) != spec:
            raise ValueError("source mismatch")

        def no_run(_):
            raise RuntimeError("missing raw record")

        raw = []
        for r in dev + test:
            f = path / (
                f"dev-{r['revision']}.json"
                if r["seed"] == DEV
                else f"test-{r['seed']}.json"
            )
            if not f.exists():
                raise RuntimeError("missing seed record")
            original = run_one(
                Job(spec["stage"], path, r["seed"], r["revision"], spec), no_run
            )
            if {k: v for k, v in original.items() if k != "units"} != r:
                raise ValueError("seed receipt changed")
            raw.append(original)
        if test:
            if read(path / "freeze.json") != d["freeze"]:
                raise ValueError("freeze drift")
            rows = raw[len(dev) :]
    if not dev[-1].get("blocked"):
        if test and spec["stage"] == "10" and not local:
            if d["statistics"].keys() != view["metrics"].keys():
                raise ValueError("incomplete metrics")
            contrasts = []
            for key, sign in view["metrics"].items():
                table = d["statistics"][key]
                if set(table["means"]) != set(methods(view)) or set(
                    table["contrasts"]
                ) != set(methods(view)[1:]):
                    raise ValueError("incomplete comparisons")
                for n in methods(view):
                    vals = np.array([r["scores"][n][key] for r in rows])
                    if table["means"][n] != {
                        "mean": float(vals.mean()),
                        "sd": float(vals.std(ddof=1)),
                    }:
                        raise ValueError("published clustered mean drift")
                if table["best"] != max(
                    view["controls"], key=lambda m: sign * table["means"][m]["mean"]
                ):
                    raise ValueError("strongest control changed")
                for m, c in table["contrasts"].items():
                    diff = (
                        table["means"][view["full"]]["mean"] - table["means"][m]["mean"]
                    )
                    if (
                        not math.isclose(diff, c["difference"], abs_tol=1e-7)
                        or not 0 < c["p"] <= 1
                        or c["clusters"] < 2
                        or c["draws"] != 10000
                        or not np.isfinite(c["ci95"]).all()
                        or len(c["ci95"]) != 2
                        or c["ci95"][0] > c["ci95"][1]
                    ):
                        raise ValueError("invalid clustered contrast")
                    contrasts.append(c)
            if holm([c["p"] for c in contrasts]) != [c["holm_p"] for c in contrasts]:
                raise ValueError("Holm correction changed")
        elif plain(infer(view, rows)) != d["statistics"]:
            raise ValueError("inferential record changed")
    elif d["statistics"]:
        raise ValueError("unexpected scores after prerequisite failure")
