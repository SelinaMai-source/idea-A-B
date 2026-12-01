"""Run the independent CPU core v4 gates."""

import argparse
import fcntl
from time import monotonic

from .common import C, CKPT, OUT, cpu, load, write
from .workflow import confirm, develop, profile, verify_math


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument(
        "phase", choices=("verify", "profile", "develop", "confirm", "report", "all")
    )
    phase = arg.parse_args().phase
    cpu()
    if phase == "report":
        from .report import execute

        execute()
        return
    CKPT.mkdir(parents=True, exist_ok=True)
    with (CKPT / "active.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if phase == "verify":
            print(verify_math()["mathematics"])
            return
        path = OUT / "wall_budget.json"
        clock = load(path) if path.exists() else dict(used_seconds=0.0, sessions=[])
        start = monotonic()
        deadline = start + C["wall_limit_seconds"] - clock["used_seconds"]
        complete = False
        try:
            if phase == "profile":
                profile(deadline)
            if phase in ("develop", "all"):
                develop(deadline)
            if phase in ("confirm", "all"):
                confirm(deadline)
            complete = True
        finally:
            used = monotonic() - start
            clock["used_seconds"] += used
            clock["sessions"].append(
                dict(
                    phase=phase,
                    wall_seconds=used,
                    status="COMPLETE" if complete else "STOPPED",
                )
            )
            write(path, clock)


if __name__ == "__main__":
    main()
