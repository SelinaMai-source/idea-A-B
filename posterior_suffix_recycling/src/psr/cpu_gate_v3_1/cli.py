"""CPU-only command entry points for the v3.1 frozen protocol."""

import argparse
from contextlib import contextmanager
import fcntl
import subprocess
import sys
from time import monotonic

from psr.utils import ROOT

from .common import C, CKPT, OUT, cpu, read, write
from .workflow import confirm, develop, profile


@contextmanager
def exclusive():
    CKPT.mkdir(parents=True, exist_ok=True)
    with (CKPT / "pipeline.lock").open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit("A CPU gate v3.1 session is already running") from exc
        yield


def verify():
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-c", "pyproject.toml"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    (OUT / "pytest.log").write_text(run.stdout)
    summary = run.stdout.strip().splitlines()[-1]
    write(
        "verification.json",
        dict(status="PASS" if not run.returncode else "FAIL", summary=summary),
    )
    print(summary, flush=True)
    run.check_returncode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("verify", "profile", "develop", "confirm", "report", "all")
    )
    cmd = parser.parse_args().command
    cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "report":
        from .report import execute

        execute()
        return
    with exclusive():
        if cmd == "verify":
            verify()
            return
        clock = (
            read("wall_budget.json")
            if (OUT / "wall_budget.json").exists()
            else dict(used_seconds=0.0, sessions=[])
        )
        started = monotonic()
        deadline = started + C["cpu_wall_cap_seconds"] - clock["used_seconds"]
        profile_result = None
        success = False
        try:
            if cmd in ("profile", "all"):
                profile_result = profile(deadline)
            if cmd in ("develop", "all"):
                develop(deadline)
            if cmd in ("confirm", "all"):
                confirm(deadline)
            success = True
        finally:
            consumed = monotonic() - started
            clock["used_seconds"] += consumed
            clock["sessions"].append(
                dict(
                    command=cmd,
                    wall_seconds=consumed,
                    status="COMPLETE" if success else "STOPPED",
                )
            )
            if profile_result:
                clock["last_profile_estimate_seconds"] = profile_result[
                    "estimated_wall_seconds"
                ]
            write("wall_budget.json", clock)


if __name__ == "__main__":
    main()
