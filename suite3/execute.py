"""Starting the next job requires a remote receipt for every predecessor."""

import sys, importlib, subprocess
from .base import ROOT, STORE, DIRS, MODULE, experiment, read, hashfile


def check(stage):
    if (
        subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
        != "12.12_v3"
    ):
        raise RuntimeError("Expected the v3 worktree")
    for prev, name in DIRS.items():
        if prev == stage:
            break
        published = read(STORE / "runs" / prev / "published.json")
        if published["metrics_sha256"] != hashfile(
            ROOT / name / "results/metrics_v3.json"
        ):
            raise ValueError("invalid predecessor")
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", published["commit"], "HEAD"],
            check=True,
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    check(stage)
    if sys.argv[2:] == ["--verify-published"]:
        receipt = read(STORE / "runs" / stage / "published.json")
        metrics = ROOT / DIRS[stage] / "results/metrics_v3.json"
        if hashfile(metrics) != receipt["metrics_sha256"]:
            raise ValueError("changed published metrics")
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", receipt["commit"], "HEAD"],
            check=True,
        )
        print("already published", stage, receipt["commit"], flush=True)
    elif stage != "summary":
        experiment(importlib.import_module("suite3." + MODULE[stage]))
