"""CPU gate v3 verification, development, confirmation and reporting."""

import argparse
from contextlib import contextmanager
import fcntl
import subprocess
import sys
import time

from psr.utils import ROOT
from .common import C, CKPT, OUT, cpu, read, write
from .workflow import confirm, develop


@contextmanager
def lock():
    CKPT.mkdir(parents=True, exist_ok=True)
    with (CKPT / "worker.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit("A CPU gate v3 worker is already active") from error
        yield


def verify():
    from . import p0, upstream_check

    started = time.perf_counter()
    p0.execute()
    upstream_check.execute()
    cmd = [sys.executable, "-m", "pytest", "-q", "-c", "pyproject.toml"]
    result = subprocess.run(
        cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    (OUT / "pytest.log").write_text(result.stdout)
    summary = result.stdout.strip().splitlines()[-1]
    write(
        "verification.json",
        {
            "status": "PASS" if result.returncode == 0 else "FAIL",
            "summary": summary,
            "seconds": time.perf_counter() - started,
        },
    )
    print(summary, flush=True)
    result.check_returncode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["verify", "develop", "confirm", "report", "all"]
    )
    args = parser.parse_args()
    cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "report":
        from .report import execute

        execute()
        return
    with lock():
        if args.command == "verify":
            verify()
            return
        cumulative = OUT / "session_seconds.json"
        previous = read(cumulative.name)["wall_seconds"] if cumulative.exists() else 0.0
        started = time.time()
        deadline = started + C["cpu_target_seconds"] - previous
        status = "INCOMPLETE"
        try:
            if args.command == "all":
                if not (OUT / "verification.json").exists():
                    verify()
                develop(deadline)
                confirm(deadline)
            elif args.command == "develop":
                develop(deadline)
            else:
                confirm(deadline)
            status = "COMPLETE"
        finally:
            write(
                cumulative.name,
                dict(
                    wall_seconds=previous + time.time() - started,
                    last=args.command,
                    status=status,
                ),
            )


if __name__ == "__main__":
    main()
