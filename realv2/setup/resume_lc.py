"""Verify the published BASC result before returning the device to the paused LC job."""

import hashlib
import json
import subprocess
from pathlib import Path

from realv2.core import LAB, ROOT, read, write


def main():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    paused = Path("/root/icml-recovery/lc-paused.json")
    home = LAB / "lcgp"
    receipt = home / "basc-handoff.json"
    current = paused.parent / "basc3/lc-paused.json"
    if current.is_file():
        paused = current
        receipt = home / "basc3-handoff.json"
    if not paused.exists() or receipt.exists():
        return
    done = read(LAB / "runs/04/done.json")
    if done["key"] == "90829fc3fb4f4c4d":
        raise ValueError("Superseded BASC report")
    if paused == current and (
        done["key"] == "02cc0969427a0e1c"
        or not read(LAB / "runs/04/report.json").get("choice")
    ):
        raise ValueError("Waiting for new BASC study")
    head = git("rev-parse", "HEAD")
    if git("ls-remote", "origin", "refs/heads/12.12_v2").split()[0] != head:
        raise RuntimeError("BASC publication unconfirmed")
    if git("diff", "--name-only", "eac9987", "--", "10_LC_NBA/legacy_rank8"):
        raise ValueError("Historical archive changed")
    series = "04_BASC/results/v2/series.json"
    if git("hash-object", series) != git("rev-parse", "HEAD:" + series) or read(
        ROOT / series
    ) != read(LAB / "runs/04/report.json"):
        raise RuntimeError("BASC report mismatch")
    old = read(paused)
    root = home / "7b0621578de53dc1"
    for name, sha in {
        **{root / k: v for k, v in old.items()},
        **{ROOT / k: v for k, v in read(root / "sources.json").items()},
    }.items():
        with name.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(name)
    # Read real UTF-8 records after importing the numerical stack.
    json.loads((home / "data/prism_train.json").read_text())
    row = {
        "remote_commit": head,
        "stage_04": done,
        "lc_key": root.name,
        "verified_files": len(old),
        "safety_steps": read(root / "judges/safety/validation.json")["steps"],
        "q3_anchors": sum(k.startswith("q3/reference/anchor-") for k in old),
    }
    if paused == current:
        job = root / "dev/r0-full/LCGP/17"
        trace = read(job / "trace.json")
        chunks = sorted(int(f.stem) for f in (job / "gen").glob("*.json"))
        if (
            len(trace) != 48
            or trace[-1][0] != 48
            or not chunks
            or chunks != list(range(0, len(chunks) * 8, 8))
        ):
            raise RuntimeError("Changed LCGP evaluation checkpoint")
        row.update(
            dev_seed=17,
            dev_steps=len(trace),
            response_batches=len(chunks),
            adapter_sha256=old["dev/r0-full/LCGP/17/adapter.pt"],
        )
    write(receipt, row)
    print("Restoring LC from verified cache", row, flush=True)


if __name__ == "__main__":
    main()
