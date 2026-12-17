"""Preserve the paused process identity. Resume only after a verified final v2 publication."""

import os
from pathlib import Path
import signal
import sys
import subprocess
from realv2.core import LAB, ROOT, read, write
from realv2.screening import git, verify_branch
from realv2.audit_reports import check
from .env_data import HOME, VALUE_ROOT, sha

FILE = VALUE_ROOT / "paused-series.json"


def identity(pid):
    proc = Path("/proc") / str(pid)
    info = (proc / "stat").read_text().split()
    args = (proc / "cmdline").read_bytes().split(b"\0")
    if (
        info[2] != "T"
        or b"--worker" not in args
        or not any(a.endswith(b"run_v2.sh") for a in args)
    ):
        raise RuntimeError("Unexpected supervisor")
    if (
        os.getpgid(pid) != pid
        or os.getsid(pid) != pid
        or (proc / "cwd").resolve() != ROOT
    ):
        raise RuntimeError("Wrong process group")
    return dict(
        pid=pid,
        start=info[21],
        boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    )


def receipt():
    p = LAB / "runs/03"
    if read(p / "report.json") != read(
        ROOT / "03_NG_CVaR_SI/results/v2/series.json"
    ) or not check("03_NG_CVaR_SI"):
        raise RuntimeError("Incomplete 03")
    if not (p / "done.json").exists() or list(p.rglob("*.partial")):
        raise RuntimeError("Unflushed job")
    return dict(
        complete=read(p / "done.json"),
        report_sha256=sha(p / "report.json"),
        result_files=len(list(p.rglob("result.json"))),
        actors=len(list(p.rglob("actor.pt"))),
    )


def main(mode):
    verify_branch()
    if mode == "record":
        pid = int((LAB.parent / "logs/priority.pid").read_text())
        for file in (LAB / "runs/03").rglob("*"):
            if file.is_file():
                with file.open("rb") as stream:
                    os.fsync(stream.fileno())
        record = dict(
            process=identity(pid), stage03=receipt(), commit=git("rev-parse", "HEAD")
        )
        print(record)
        write(FILE, record)
        return
    if mode != "resume":
        raise ValueError(mode)
    done = read(HOME / "done.json")
    r = read(ROOT / "10_LC_NBA/results/metrics_v2.json")
    if (
        not r.get("screens")
        or r["status"] != done["status"]
        or r["key"] != done["key"]
        or not check("10_LC_NBA")
    ):
        raise RuntimeError("No final result")
    head = git("rev-parse", "HEAD")
    if git("ls-remote", "origin", "refs/heads/12.12_v2").split()[0] != head:
        raise RuntimeError("Push verification failed")
    if FILE.exists():
        record = read(FILE)
        if record["stage03"] != receipt():
            raise RuntimeError("Changed 03 record")
        pid = record["process"]["pid"]
        if Path(f"/proc/{pid}").exists():
            if identity(pid) != record["process"]:
                raise RuntimeError("Changed supervisor")
            os.killpg(pid, signal.SIGCONT)
            print("Continued verified series", pid, head, flush=True)
            FILE.replace(FILE.with_name("resumed-series.json"))
            return
    # A new machine session can continue from the on-disk stage receipts.
    subprocess.run(["bash", "run_v2.sh"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main(sys.argv[1])
