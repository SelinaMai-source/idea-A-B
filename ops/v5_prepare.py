"""Prepare seed-17 kitchen partners and simulations while 11 uses the device."""

import fcntl
import os
import shutil
from pathlib import Path

from suite5 import relay
from suite5.core import DEV, Job, authorize, config, source_id, sources

STORE = relay.STORE


def install(staging, run, files=None):
    # A concurrent official worker always wins. Only link complete files from
    # the isolated cache, never its partials, decisions or evaluation outputs.
    if files is None:
        files = [
            *staging.glob(f"bc/*-{DEV}.pt"),
            *staging.glob(f"dev/{DEV}/shared/pairs/*/*/*.json"),
        ]
    for src in files:
        dst = run / src.relative_to(staging)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except FileExistsError:
            continue


def partners():
    from importlib import import_module

    from suite4.worlds import kitchen

    planner = import_module("11_CERT_RSI.planner_v5")
    src = sources("11")
    key = source_id(src)
    run = STORE / "runs/11" / key
    staging = STORE / "prep/11" / key
    spec = config("11")
    job = Job("11", run, DEV, 0, spec)
    if (run / "freeze.json").exists() or relay.receipt("11"):
        return
    authorize(job)
    prep = Job("11", staging, DEV, 0, spec)
    authorize(prep)
    for layout in (*planner.FIT_LAYOUTS, planner.CERT_LAYOUT, planner.TRANSFER["dev"]):
        rel = Path("bc") / f"{layout}-{job.rng('partner', 0)}.pt"
        if (run / rel).exists():
            continue
        kitchen(prep, layout)
        if (run / "freeze.json").exists() or relay.receipt("11"):
            return
        if sources("11") != src:
            raise RuntimeError("11 source drift")
        install(staging, run, [staging / rel])
        print("CPU 11 partner ready", layout, flush=True)


def prepare():
    from suite5.cate import collect

    src = sources("05")
    key = source_id(src)
    run = STORE / "runs/05" / key
    staging = STORE / "prep/05" / key
    spec = config("05")
    job = Job("05", run, DEV, 0, spec)
    authorize(job)
    prep = Job("05", staging, DEV, 0, spec)
    authorize(prep)
    print("CPU 05 preparation", key, os.getpid(), flush=True)
    rows = collect(prep)
    if sources("05") != src:
        raise RuntimeError("05 source drift")
    if relay.receipt("05") or relay.receipt("11"):
        return
    authorize(job)
    install(staging, run)
    print("CPU 05 ready", [len(r) for r in rows], flush=True)


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only")
    with (STORE / "prepare05.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        relay.branch()
        if relay.receipt("05") or relay.receipt("11"):
            return
        proof = relay.read(STORE / "release.json")
        if not proof.get("v4") or proof != {
            "v4": relay.prior_head(),
            "v5_base": relay.BASELINE,
        }:
            raise RuntimeError("unverified v4 handoff")
        status = (STORE / "logs/queue.status").read_text().split()
        if not set(status).intersection({"stage=03", "stage=11"}) or any(
            t.startswith("exit=") for t in status
        ):
            return
        if shutil.disk_usage(STORE).free < 13 * 2**30:
            return
        cg = Path("/sys/fs/cgroup")
        limit = (cg / "memory.max").read_text().strip()
        if (
            limit != "max"
            and int(limit) - int((cg / "memory.current").read_text()) < 6 * 2**30
        ):
            return
        partners()
        prepare()


if __name__ == "__main__":
    main()
