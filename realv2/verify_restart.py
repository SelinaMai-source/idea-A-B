"""Require a real inter-process restart on a separate training-only subset."""

from .core import RUN, read, write
from .protocol import FULL, directory, parameters


def verify():
    path = directory(parameters(FULL, 42, "smoke"))
    first = read(path / "checkpoint-2/complete.json")
    last = read(path / "checkpoint-4/complete.json")
    saved = read(path / "resumed.json")
    if (
        first["pid"] == last["pid"]
        or saved["step"] != 2
        or saved["optimizer_steps"] != [2]
        or saved["scheduler_epoch"] != 2
        or saved["microbatches"] != 8
        or last["control"]["updates"] != 16
        or read(path / "trained.json")["step"] != 4
        or first["control"]["trace"] != last["control"]["trace"]
    ):
        raise RuntimeError("Incomplete checkpoint round trip")
    write(
        RUN / "restart-verified.json",
        {"initial_pid": first["pid"], "restored": saved, "final_step": 4},
    )
    print(
        "verified separate process, optimizer and schedule resumed from step 2 through 4"
    )


if __name__ == "__main__":
    verify()
