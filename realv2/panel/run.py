"""Isolate seeds, lock test, and publish aggregates."""

import dataclasses
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

from realv2.core import LAB, ROOT, SEEDS, digest, read, write
from realv2.inference import summary

from .common import Job, average, seed_all

ORDER = {
    "04": ("04_BASC", "cook"),
    "05": ("05_A_DOS", "stop"),
    "06": ("06_WHI_MEM", "memory"),
    "08": ("08_DR_CR", "reflection"),
    "03": ("03_NG_CVaR_SI", "risk"),
}


def seeds(stage):
    return SEEDS[:3] if stage == "08" else SEEDS


def module(stage):
    return importlib.import_module("realv2.panel." + ORDER[stage][1])


def fingerprint(stage):
    src = Path(__file__).parent
    files = [src / (name + ".py") for name in ("run", "common", ORDER[stage][1])]
    files.extend([src.parent / "core.py", src.parent / "inference.py"])
    files.extend(
        [ROOT / "reports/v2/panel_inputs.json", src.parent / "setup/panel_audit.py"]
    )
    if stage == "03":
        files.append(src / "physics.py")
    if stage == "05":
        files.append(src / "cook.py")
    if stage == "08":
        files.append(src / "alf_bridge.py")
    if stage == "06":
        files.extend(
            [ROOT / f"reproduction/long_{key}.json" for key in ("bm25", "stella")]
        )
        files.append(LAB.parent / "v1/repos/LongMemEval/src/evaluation/evaluate_qa.py")
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def worker(job):
    import torch

    if job.key != digest(json.dumps(fingerprint(job.stage), sort_keys=True))[:16]:
        raise RuntimeError("Sources changed during run")
    if job.testing:
        lock = read(job.base / "freeze.json")
        if (
            lock["key"] != job.key
            or job.rev != lock["revision"]
            or tuple(lock["removed"]) != job.removed
            or job.seed not in seeds(job.stage)
        ):
            raise RuntimeError("Test is locked")
    elif job.phase != "dev" or job.seed not in seeds(job.stage):
        raise ValueError(job)
    seed_all(job.seed)
    job.event("running")
    try:
        values = module(job.stage).run(job)
        for metrics in values.values():
            average([metrics])
        write(job.folder / "metrics.json", values)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def panel(stage, key, phase, revision, removed):
    def execute(seed):
        job = Job(stage, phase, seed, revision, tuple(removed), key)
        path = job.folder / "metrics.json"
        if not path.is_file():
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "realv2.panel.run",
                    "worker",
                    json.dumps(dataclasses.asdict(job)),
                ],
                check=True,
            )
        return seed, read(path)

    # Each child owns its RNG, optimizer and checkpoint directory.
    with ThreadPoolExecutor(5 if stage in ("04", "03") else 1) as pool:
        by_seed = dict(pool.map(execute, seeds(stage)))
    names = set(next(iter(by_seed.values())))
    if any(set(m) != names for m in by_seed.values()):
        raise ValueError("Methods differ between seeds")
    return {name: {s: b[name] for s, b in by_seed.items()} for name in sorted(names)}


def publish(stage, report):
    from realv2.publish import publish_report

    publish_report(stage, report)


def run(stage):
    base = LAB / "runs" / stage
    if (base / "done.json").exists():
        if (
            read(base / "done.json")["key"]
            != digest(json.dumps(fingerprint(stage), sort_keys=True))[:16]
        ):
            raise RuntimeError("Completed study source has changed")
        print(stage, "already reported")
        return
    if stage in ("04", "05", "06", "08"):
        from realv2.setup.panel_audit import main as verify_inputs

        verify_inputs()
    alg = module(stage)
    fp = fingerprint(stage)
    key = digest(json.dumps(fp, sort_keys=True))[:16]
    lock = base / "freeze.json"
    if lock.exists() and read(lock)["key"] != key:
        raise RuntimeError("Frozen protocol differs. Test remains closed.")
    report = {
        "direction": ORDER[stage][0],
        "sources": fp,
        "dev": [],
        "protocol": alg.__doc__,
    }
    removed = []
    for rev in (0, 1, 2, 2):
        rows = panel(stage, key, "dev", rev, removed)
        means = {k: average(v.values()) for k, v in rows.items()}
        failed = alg.gate(means, removed)
        report["dev"].append(
            {
                "revision": rev,
                "removed": list(removed),
                "failed": failed,
                "seeds": rows,
                "means": means,
            }
        )
        write(base / "development.json", report)
        if not failed:
            break
        if rev == 2:
            if removed:
                break
            removed = sorted(set(failed) & set(alg.OPTIONAL))
            if stage == "04" and "Inertia" in removed:
                # Check the prespecified two-component reduction exactly once.
                removed = ["Inertia"]
            if stage == "04" and removed != ["Inertia"]:
                # Inertia multiplies the implicit term. Removing the latter
                # would leave no Stackelberg sensitivity to validate.
                break
            if not removed or set(removed) == set(alg.OPTIONAL):
                break
    if failed:
        if lock.exists():
            raise RuntimeError(
                "Cannot replace a frozen study with a negative development result"
            )
        report["status"] = "negative dev, test locked"
    else:
        decision = {
            "key": key,
            "revision": rev,
            "removed": removed,
            "seeds": list(seeds(stage)),
            "metrics": alg.METRICS,
        }
        if lock.exists() and read(lock) != decision:
            raise RuntimeError("Frozen configuration mismatch")
        if not lock.exists():
            write(lock, decision)
        test = panel(stage, key, "test", rev, removed)
        report["freeze"] = decision
        report["test"] = test
        if stage == "08":
            report["statistics"] = alg.paired_test(
                [Job(stage, "test", s, rev, tuple(removed), key) for s in seeds(stage)]
            )
        else:
            report["statistics"] = summary(test, alg.FULL, alg.BASELINES, alg.METRICS)
        if stage == "06":
            report["paired_question_sensitivity"] = alg.question_intervals(
                [Job(stage, "test", s, rev, tuple(removed), key) for s in SEEDS]
            )
        report["test_failures"] = alg.gate(
            {k: average(v.values()) for k, v in test.items()}, removed
        )
        report["status"] = f"locked {len(seeds(stage))}-seed test"
    if stage == "08":
        report["examples"] = alg.examples(
            Job(
                stage,
                "test" if "test" in report else "dev",
                seeds(stage)[0],
                rev,
                tuple(report.get("freeze", report["dev"][-1])["removed"]),
                key,
            )
        )
    write(base / "report.json", report)
    publish(stage, report)
    write(base / "done.json", {"status": report["status"], "key": key})
    write(base / "progress.json", {"stage": stage, "status": report["status"]})


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        spec = json.loads(sys.argv[2])
        spec["removed"] = tuple(spec["removed"])
        worker(Job(**spec))
    else:
        run(sys.argv[1])
