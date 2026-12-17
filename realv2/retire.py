"""Host-specific, opt-in retirement of experiment scratch after six verified pushes.

The private inventory and backups stay outside the repository. A missing marker,
unverified Git tree, active supervisor, or failed backup blocks deletion.
"""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tarfile
from pathlib import Path

BASE = Path("/root/autodl-tmp")
ROOT = BASE / "workdir"
SAFE = Path("/root/icml-recovery")
PLAN = SAFE / "requested-cleanup-v2.json"
NAMES = ("04_BASC", "10_LC_NBA", "03_NG_CVaR_SI", "05_A_DOS", "06_WHI_MEM", "08_DR_CR")
STATIC = (
    "v1",
    "v2",
    "cache",
    "datasets",
    "models",
    ".venv",
    "tmp",
    "logs",
    "getweights.py",
    "env.sh",
)
BRANCH = "12.12_v2"


def read(p):
    return json.loads(p.read_text())


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args], text=True).strip()


def signature(p):
    s = p.lstat()
    return [s.st_ino, s.st_size, s.st_mtime_ns]


def leaves(p):
    if p.is_symlink() or p.is_file():
        yield p
    elif p.is_dir():
        for d, dirs, files in os.walk(p):
            for name in files + dirs:
                item = Path(d) / name
                mode = item.lstat().st_mode
                if stat.S_ISREG(mode) or stat.S_ISLNK(mode):
                    yield item


def snapshot():
    if PLAN.exists():
        raise FileExistsError(PLAN)
    if BASE.resolve() != BASE or ROOT.resolve() != ROOT:
        raise ValueError("Unexpected host")
    if git("branch", "--show-current") != BRANCH:
        raise ValueError(BRANCH)
    SAFE.mkdir(mode=0o700, exist_ok=True)
    obj = {"root": ROOT.stat().st_ino, "parent": git("rev-parse", "HEAD"), "files": {}}
    for folder in STATIC:
        for p in leaves(BASE / folder):
            obj["files"][str(p.relative_to(BASE))] = signature(p)
    tmp = PLAN.with_suffix(".partial")
    tmp.write_text(json.dumps(obj))
    tmp.replace(PLAN)
    print("Recorded", len(obj["files"]), "private inventory entries")


def check():
    plan = read(PLAN)
    if ROOT.stat().st_ino != plan["root"] or ROOT.resolve() != ROOT:
        raise ValueError("Workspace replaced")
    if "stage=finished exit=0" not in (BASE / "logs/priority.status").read_text():
        raise RuntimeError("Series incomplete")
    if git("branch", "--show-current") != BRANCH or git("status", "--porcelain"):
        raise RuntimeError("Workspace changed")
    git("merge-base", "--is-ancestor", plan["parent"], "HEAD")
    if git("diff", "--name-only", "e8ff701", "HEAD", "--", "10_LC_NBA/legacy_rank8"):
        raise RuntimeError("Archive changed")
    remote = git("ls-remote", "origin", f"refs/heads/{BRANCH}").split()[0]
    if remote != git("rev-parse", "HEAD"):
        raise RuntimeError("Remote differs")
    for name in NAMES:
        k = name[:2]
        folder = BASE / "v2" / ("lcgp" if k == "10" else "runs/" + k)
        marker = read(folder / "done.json")
        report = (
            folder / marker["key"] / "report.json"
            if k == "10"
            else folder / "report.json"
        )
        out = ROOT / name / "results"
        if read(out / "v2/series.json") != read(report):
            raise RuntimeError(name)
        if read(out / "metrics_v2.json")["status"] != marker["status"]:
            raise RuntimeError(name)
        paths = [
            out / x
            for x in [
                "v2/series.json",
                "metrics_v2.json",
                "ablations_v2.json",
                "stress_test_v2.json",
                "optimization_log_v2.md",
                "plot_main_v2.png",
                "plot_ablation_v2.png",
                "plot_stress_v2.png",
            ]
        ]
        if k == "04" and "config" in read(report):
            paths.extend(
                out / filename
                for filename in (
                    "episodes_v2.csv",
                    "training_v2.csv",
                    "plot_pareto_v2.png",
                    "plot_long_horizon_v2.png",
                )
            )
        if k == "04" and "choice" in read(report):
            paths.extend(
                out / filename
                for filename in (
                    "v2/replay.json",
                    "v2/gradient_probe.json",
                    "plot_calibration_v2.png",
                )
            )
        paths.append(ROOT / name / "REPORT.md")
        if k in ("10", "08"):
            paths.append(out / "qualitative_examples_v2.json")
        for p in paths:
            if p.is_symlink() or git("hash-object", str(p)) != git(
                "rev-parse", "HEAD:" + str(p.relative_to(ROOT))
            ):
                raise RuntimeError(p)
    return plan, remote


def preserve(rel):
    # Keep the non-replaceable outputs and helper scripts privately. Public
    # model files, third-party packages and superseded optimizer states expire.
    if rel.startswith(("v2/runs/", "v2/lcgp/")) and not rel.startswith(
        "v2/lcgp/models/"
    ):
        return rel.endswith((".json", ".jsonl", ".md", ".py", ".log", ".yaml")) or (
            rel.endswith("/adapter.pt") and "/test/" in rel
        )
    if rel.startswith("v1/"):
        return not rel.startswith(("v1/data/", "v1/envs/", "v1/models/"))
    return (
        rel.startswith(("tmp/", "logs/", "datasets/"))
        or rel.endswith((".py", ".sh"))
        and "/" not in rel
    )


def retire():
    plan, remote = check()
    dest = SAFE / remote
    dest.mkdir(mode=0o700, exist_ok=True)
    table = {}
    generated = []
    for name in NAMES:
        k = name[:2]
        root = BASE / "v2" / ("lcgp" if k == "10" else "runs/" + k)
        generated.append(
            str((root / read(root / "done.json")["key"]).relative_to(BASE)) + "/"
        )
    for folder in STATIC:
        for p in leaves(BASE / folder):
            rel = str(p.relative_to(BASE))
            if p.is_symlink() and not p.parent.resolve().is_relative_to(BASE):
                continue
            dynamic = rel.startswith(
                tuple(generated) + ("logs/priority",)
            ) and rel.endswith((".json", ".jsonl", ".pt", ".log", ".status", ".pid"))
            if (
                p.name
                in {
                    "development.json",
                    "freeze.json",
                    "done.json",
                    "progress.json",
                    "report.json",
                }
                or p.name.startswith("progress-")
            ) and rel.startswith(("v2/runs/", "v2/lcgp/")):
                dynamic = True
            if dynamic or signature(p) == plan["files"].get(rel):
                table[rel] = signature(p)
    archive = dest / "private.tar.gz"
    if shutil.disk_usage(SAFE).free < 3 * 2**30 + sum(
        v[1] for r, v in table.items() if preserve(r)
    ):
        raise RuntimeError("Backup space insufficient")
    with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
        for r in table:
            if preserve(r):
                tar.add(BASE / r, arcname=r, recursive=False)
    subprocess.run(["gzip", "-t", archive], check=True)
    with archive.open("rb") as f:
        (dest / "sha256").write_text(
            hashlib.file_digest(f, "sha256").hexdigest() + "\n"
        )
    # Recheck after copying. Do not modify credentials, platform databases,
    # network settings, unrecognized files or a changed working copy.
    plan2, confirmed = check()
    if confirmed != remote or plan2 != plan:
        raise RuntimeError("Confirmation changed")
    os.chdir(SAFE)
    shutil.copytree(ROOT, dest / "workdir", symlinks=True)
    subprocess.run(["git", "-C", dest / "workdir", "fsck", "--no-dangling"], check=True)
    if git("status", "--porcelain") or git("rev-parse", "HEAD") != remote:
        raise RuntimeError("Concurrent edits")
    if subprocess.run(
        ["diff", "-qr", "--no-dereference", "--exclude=index", ROOT, dest / "workdir"],
        check=False,
    ).returncode:
        raise RuntimeError("Copy differs")
    for rel, sig in table.items():
        p = BASE / rel
        if p.parent.resolve() != p.parent or not p.parent.is_relative_to(BASE):
            continue
        if (p.is_symlink() or p.is_file()) and signature(p) == sig:
            p.unlink()
    for name in STATIC:
        for directory, _, _ in os.walk(BASE / name, topdown=False):
            try:
                Path(directory).rmdir()
            except OSError:
                pass
    if not git("status", "--porcelain") and git("rev-parse", "HEAD") == remote:
        subprocess.run(
            [
                "diff",
                "-qr",
                "--no-dereference",
                "--exclude=index",
                ROOT,
                dest / "workdir",
            ],
            check=True,
        )
        shutil.rmtree(ROOT)
    PLAN.rename(dest / "retired.json")
    print("Retired verified experiment scratch", remote, flush=True)


def wait():
    with (SAFE / "watch.lock").open("a") as watcher:
        try:
            fcntl.flock(watcher, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        print("Awaiting a successful series exit", flush=True)
        with (
            (BASE / "v2/series.lock").open("a") as series,
            (BASE / "v2/gpu.lock").open("a") as gpu,
        ):
            fcntl.flock(series, fcntl.LOCK_EX)
            fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
            retire()


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["inventory", "check", "wait"])
    action = parser.parse_args().action
    {"inventory": snapshot, "check": check, "wait": wait}[action]()
