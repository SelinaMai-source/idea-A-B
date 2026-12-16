"""Read only. Safe during GPU execution, Git handoff and checkpoint writes."""

from pathlib import Path
import hashlib, json, subprocess

BASE = Path("/root/autodl-tmp")
LOGS = BASE / "logs"
ROOT = BASE / "workdir"
V = BASE / "v1"


def read(path):
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        return ""


def main():
    for tag in ["pipeline_v1", "v1-queue", "v1-final", "controlled"]:
        pid = read(LOGS / (tag + ".pid"))
        state = read(LOGS / (tag + ".status"))
        if pid.isdigit():
            running = (Path("/proc") / pid).exists() and not state.startswith("exit ")
            print(f"{tag:13} pid={pid}  {'active' if running else 'inactive'}  {state}")
    paths = list((V / "artifacts/long").glob("6effa148ca96*/[0-9][0-9][0-9].json"))
    if paths:
        print(f"Stella        {len(paths)}/500")
    print("Controlled    dev    test   lock   report    local commit")
    history = subprocess.check_output(
        ["git", "-C", str(ROOT), "log", "--format=%h %s", "-50"], text=True
    ).splitlines()
    for k in "02 04 06 07 10 05 08 03 09 01".split():
        folder = next(ROOT.glob(k + "_*"))
        work = V / "controlled/runs" / folder.name
        lock = read(work / "test.lock")
        if lock:
            cfg = json.loads(lock)["design"]
            encoded = json.dumps(
                cfg, sort_keys=True, allow_nan=False, separators=(",", ":")
            ).encode()
            work = work / hashlib.sha256(encoded).hexdigest()
        elif work.is_dir():
            dirs = [p for p in work.iterdir() if (p / "dev").exists()]
            if dirs:
                work = max(dirs, key=lambda p: (p / "dev").stat().st_mtime)
        n = [len(list((work / s).glob("*.json"))) for s in ["dev", "test"]]
        msg = (
            "feat(v1): complete 5-seed same-backbone ICML evaluation for " + folder.name
        )
        head = next((row.split()[0] for row in history if row.endswith(msg)), "-")
        report = (
            "saved" if (folder / "results/controlled_manifest.json").exists() else "-"
        )
        print(
            f"{folder.name:14}{n[0]}/5    {n[1]}/5    {'yes' if lock else '-':5}  {report:9} {head}"
        )


if __name__ == "__main__":
    main()
