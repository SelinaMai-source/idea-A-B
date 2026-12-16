"""Run LC dev, make a prospective lock, run one paired test panel, report honestly."""

import hashlib
import json
import statistics
import subprocess
import sys

from .core import ROOT, RUN, SEEDS, read, write
from .inference import summary
from .protocol import BASELINES, COMPONENTS, FULL, TAU, directory, parameters

DEV_SEEDS = SEEDS[:2]
OUT = ROOT / "10_LC_NBA/results/v2"
METRICS = {
    "nsw": 1,
    "safety_violation_rate": -1,
    "preference_accuracy": 1,
    "generation_vs_rejected": 1,
}


def manifest():
    files = list((ROOT / "realv2").glob("*.py")) + [
        ROOT / "reports/v2/verified_sources.json",
        RUN / "pairs-train.json",
        RUN / "pairs-dev.json",
        RUN / "cost.joblib",
    ]

    def sha(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    return {p.name: sha(p) for p in files}


def run(cfg):
    path = directory(cfg)
    for stage, done in [("train", "trained.json"), ("evaluate", "metrics.json")]:
        if (path / done).exists():
            continue
        write(RUN / "current.json", {"stage": stage, "job": cfg})
        print("running", stage, path.name, flush=True)
        subprocess.run(
            [sys.executable, "-m", "realv2.worker", stage, str(path)], check=True
        )
        if not (path / done).is_file():
            raise RuntimeError(f"{done} missing")
    return read(path / "metrics.json")


def ablations(removed):
    return ["No-" + k for k in COMPONENTS if k not in removed]


def dev_round(revision, removed):
    panel = {}
    for method in [FULL, *ablations(removed)]:
        panel[method] = {
            seed: run(
                parameters(method, seed, "dev", revision=revision, removed=removed)
            )
            for seed in DEV_SEEDS
        }
    means = {
        m: {k: statistics.mean(v[k] for v in b.values()) for k in METRICS}
        for m, b in panel.items()
    }
    # Never make a positive component claim from a tie.
    failed = [
        m[3:] for m in ablations(removed) if means[m]["nsw"] >= means[FULL]["nsw"]
    ]
    safe = all(r["safety_violation_rate"] <= TAU for r in panel[FULL].values())
    result = {
        "revision": revision,
        "removed": sorted(removed),
        "per_seed": panel,
        "means": means,
        "nonpositive_components": failed,
        "passes_safety": safe,
    }
    write(RUN / f"dev-round-{revision}-removed-{len(removed)}.json", result)
    print("dev round", revision, means, "nonpositive", failed, "safe", safe, flush=True)
    return result


def development():
    history = []
    removed = []
    for revision in range(3):
        decision = dev_round(revision, removed)
        history.append(decision)
        if not decision["nonpositive_components"] and decision["passes_safety"]:
            break
    if decision["nonpositive_components"] and set(
        decision["nonpositive_components"]
    ) != set(COMPONENTS):
        removed = decision["nonpositive_components"]
        decision = dev_round(revision, removed)
        history.append(decision)
    # Report the matched baselines and rating stress even on a negative dev result.
    baselines = {
        m: {s: run(parameters(m, s, "dev")) for s in DEV_SEEDS} for m in BASELINES
    }
    stress = stress_panel("dev", revision, removed, DEV_SEEDS)
    passed = bool(decision["passes_safety"] and not decision["nonpositive_components"])
    write(
        RUN / "development.json",
        {"rounds": history, "baselines": baselines, "stress": stress, "passed": passed},
    )
    if not passed:
        write(RUN / "current.json", {"stage": "dev-gate-failed", "test_locked": True})
        print("Gate failed. No test run or positive component claim.", flush=True)
        return None
    cfgs = [
        parameters(
            m,
            s,
            "test",
            revision=0 if m in BASELINES else revision,
            removed=() if m in BASELINES else removed,
        )
        for m in (FULL, *ablations(removed), *BASELINES)
        for s in SEEDS
    ]
    for m in stress_methods(removed):
        cfgs.extend(
            parameters(m, s, "test", x, revision, removed)
            for s in SEEDS
            for x in (5, 10)
        )
    freeze = {
        "manifest": manifest(),
        "revision": revision,
        "removed": removed,
        "runs": cfgs,
        "seeds": SEEDS,
        "dev_seeds": DEV_SEEDS,
        "metrics": METRICS,
        "tau": TAU,
    }
    write(RUN / "freeze.json", freeze)
    return freeze


def stress_methods(removed):
    return [FULL] if "Norm" in removed else [FULL, "No-Norm"]


def stress_panel(phase, revision, removed, seeds):
    from .evaluate import stability

    results = []
    for method in stress_methods(removed):
        for seed in seeds:
            nominal = parameters(method, seed, phase, 1, revision, removed)
            run(nominal)
            for x in (5, 10):
                stressed = parameters(method, seed, phase, x, revision, removed)
                m = run(stressed)
                results.append(
                    {
                        "config": stressed,
                        "metrics": m,
                        "change": stability(nominal, stressed),
                    }
                )
    return results


def locked_test(lock):
    if lock["manifest"] != manifest():
        raise RuntimeError("Study or training data changed after freeze")
    if not (RUN / "cost-test.json").exists():
        from .cost import labeled, load, report

        write(RUN / "cost-test.json", report(load(), labeled("test")))
    subprocess.run([sys.executable, "-m", "realv2.pairs", "test"], check=True)
    panel = {}
    for cfg in lock["runs"]:
        if cfg["stress"] == 1:
            panel.setdefault(cfg["method"], {})[cfg["seed"]] = run(cfg)
    stress = stress_panel("test", lock["revision"], lock["removed"], SEEDS)
    stats = summary(panel, FULL, BASELINES, METRICS)
    write(
        RUN / "test-results.json",
        {"per_seed": panel, "statistics": stats, "stress": stress},
    )


def publish():
    git = lambda *args: subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True
    ).strip()
    if git("branch", "--show-current") != "12.12_v2":
        raise RuntimeError("Wrong branch, skipping publication")
    names = ["cost-dev", "development", "freeze", "cost-test", "test-results"]
    files = []
    for name in names:
        src = RUN / f"{name}.json"
        if src.is_file():
            dest = OUT / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(
                json.dumps(read(src), indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
            files.append(str(dest.relative_to(ROOT)))
    git("add", "--", *files)
    if git("diff", "--cached", "--name-only", "--", *files):
        status = (
            "locked five-seed results"
            if (RUN / "test-results.json").is_file()
            else "negative development gate, test locked"
        )
        git(
            "-c",
            "user.name=Codex",
            "-c",
            "user.email=codex@openai.com",
            "commit",
            "--only",
            "-m",
            "LC-NBA v2: " + status,
            "--",
            *files,
        )
    git("push", "origin", "12.12_v2")


def main():
    lock = (
        read(RUN / "freeze.json") if (RUN / "freeze.json").exists() else development()
    )
    if lock:
        locked_test(lock)
    publish()
    if lock:
        write(
            RUN / "current.json", {"stage": "LC-complete", "next_direction": "04_BASC"}
        )
    else:
        sys.exit(3)


if __name__ == "__main__":
    main()
