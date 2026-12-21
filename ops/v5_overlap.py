"""Fill the 03 CPU window with registered 11 development work. Never publish here."""

import fcntl
import os
import shutil
import subprocess
import sys
from pathlib import Path

from suite5 import relay
from suite5.core import DEV, Job, config, run_one, source_id, sources

STORE = relay.STORE


def cpu_owner():
    status = (STORE / "logs/queue.status").read_text().split()
    if not {"stage=03", "device=cpu"} <= set(status) or relay.receipt("03"):
        return None
    pid = int(next(item[4:] for item in status if item.startswith("pid=")))
    proc = Path("/proc") / str(pid)
    if (
        not (proc / "fd/7").samefile(STORE / "queue.lock")
        or "FLOCK  ADVISORY  WRITE" not in (proc / "fdinfo/7").read_text()
    ):
        raise RuntimeError("missing exclusive queue lock")
    if not (proc / "cwd").samefile(relay.ROOT) or (proc / "fd/8").exists():
        raise RuntimeError("expected CPU supervisor")
    for child in (proc / f"task/{pid}/children").read_text().split():
        worker = Path("/proc") / child
        try:
            argv = (worker / "cmdline").read_bytes().split(b"\0")
            env = (worker / "environ").read_bytes().split(b"\0")
            if (
                argv[1:4] == [b"-m", b"suite5.publish", b"03"]
                and b"CUDA_VISIBLE_DEVICES=" in env
                and f"V5_SUPERVISOR={pid}".encode() in env
            ):
                return pid
        except FileNotFoundError:
            continue
    return None


def preflight():
    relay.branch()
    proof = relay.read(STORE / "release.json")
    if not proof.get("v4") or proof != {
        "v4": relay.prior_head(),
        "v5_base": relay.BASELINE,
    }:
        raise RuntimeError("unverified v4 handoff")
    if shutil.disk_usage(STORE).free < 12 * 2**30:
        raise RuntimeError("insufficient storage")
    free = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    if int(free.strip()) < 22000:
        raise RuntimeError("insufficient GPU memory")


def preview(owner):
    src = sources("11")
    run = STORE / "runs/11" / source_id(src)
    if relay.receipt("11") or (run / "freeze.json").exists() or any(run.glob("test-*")):
        return
    index = run / "source.json"
    if index.exists() and relay.read(index) != src:
        raise RuntimeError("11 source mismatch")
    if not index.exists():
        relay.write(index, src)
    spec = config("11")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    from suite5.certify import panel

    # The supervisor alone handles failure after the complete first panel.
    for rev in range(len(spec["revisions"])):
        if cpu_owner() != owner:
            break
        row = run_one(Job("11", run, DEV, rev, spec), panel)
        if sources("11") != src:
            raise RuntimeError("11 source drift")
        print("dev complete", rev, row["failed"], flush=True)
        if (
            run.name == "9d16ac352c6be2238497"
            or not row["failed"]
            or (row.get("blocked") and not row.get("retryable"))
        ):
            break


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("source env_v5.sh first")
    if not cpu_owner():
        return 75
    with (STORE.parent / "v2/gpu.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("GPU already assigned")
            return 75
        preflight()
        owner = cpu_owner()
        if owner:
            print(
                "GPU dev 11", os.getpid(), "alongside CPU supervisor", owner, flush=True
            )
            preview(owner)
        else:
            return 75


if __name__ == "__main__":
    sys.exit(main())
