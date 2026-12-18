"""Single GPU alongside the live CPU controller. Each process serves one stage."""

import shutil
import subprocess
import sys
import time
from pathlib import Path

from suite4 import core as c
from suite4 import handoff as h

# Only the CPU study currently running may have an outstanding receipt.
PAIRS = {"03": ("05", "10", "11", "12", "13"), "14": ("15", "08")}
GIB = 1 << 30
LOG = c.BASE / "logs"


def resources():
    total, free = map(
        int,
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .split(","),
    )
    cg = Path("/sys/fs/cgroup")
    stat = dict(row.split() for row in (cg / "memory.stat").read_text().splitlines())
    # File cache is reclaimable. Keep anonymous allocations, shared memory,
    # kernel allocations and dirty pages charged against available headroom.
    hard = (cg / "memory.max").read_text().strip()
    limit = 1 << 60 if hard == "max" else int(hard)
    used = int((cg / "memory.current").read_text())
    reclaimable = max(
        0,
        int(stat["file"])
        - sum(
            int(stat.get(k, 0))
            for k in ("shmem", "file_dirty", "file_writeback", "unevictable")
        ),
    )
    ram = min(
        limit - used + reclaimable,
        int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        * 1024,
    )
    disk = shutil.disk_usage(c.BASE).free
    print(
        "free MiB",
        {"gpu": free, "host_estimate": ram >> 20, "disk": disk >> 20},
        flush=True,
    )
    return free >= max(22000, total - 1300) and ram >= 24 * GIB and disk >= 15 * GIB


def predecessor_stages(cpu, gpu):
    if gpu not in PAIRS[cpu]:
        raise ValueError("not an independent GPU successor")
    stages = list(c.DIRS)
    return [s for s in stages[: stages.index(gpu)] if s != cpu]


def check_owner(pid, cpu, parked):
    proc = Path("/proc") / str(pid)
    state = (proc / "status").read_text().split("State:")[1].split()[0]
    words = (LOG / "queue.status").read_text().split()
    if not (
        pid > 1
        and f"pid={pid}" in words
        and f"stage={cpu}" in words
        and any(x.startswith("attempt=") for x in words)
        and (proc / "cwd").resolve() == c.ROOT
        and (proc / "cmdline").read_bytes().endswith(b"/run_v4.sh\0--worker\0")
        and (state == "T" if parked else state == "S")
    ):
        raise RuntimeError("supervisor changed")
    for n, path in [(7, c.BASE / "queue.lock"), (8, c.BASE.parent / "v2/gpu.lock")]:
        if (
            not (proc / f"fd/{n}").samefile(path)
            or "FLOCK  ADVISORY  WRITE" not in (proc / f"fdinfo/{n}").read_text()
        ):
            raise RuntimeError("supervisor lost exclusive lock")
    if not parked:
        children = (proc / f"task/{pid}/children").read_text().split()
        if len(children) != 1 or not Path(
            "/proc", children[0], "cmdline"
        ).read_bytes().endswith(b"-m\0suite4.publish\0" + cpu.encode() + b"\0"):
            raise RuntimeError("expected a running CPU study")


def published(s):
    f = c.BASE / "runs" / s / "published.json"
    if not f.exists():
        return False
    rec = c.read(f)
    metric = c.ROOT / c.DIRS[s] / "results/metrics_v4.json"
    if rec["sha256"] != c.hashfile(metric):
        raise RuntimeError("published metric drift")
    h.git("merge-base", "--is-ancestor", rec["commit"], "HEAD")
    return True


def guard(pid, cpu, stage):
    h.branch()
    check_owner(pid, cpu, True)
    # The GPU worker must inherit the overlap mutex from the launch shell.
    lock = c.BASE / "overlap.lock"
    if (
        not Path("/proc/self/fd/9").samefile(lock)
        or "FLOCK  ADVISORY  WRITE" not in Path("/proc/self/fdinfo/9").read_text()
    ):
        raise RuntimeError("missing GPU overlap lock")
    for s in predecessor_stages(cpu, stage):
        if not published(s):
            raise RuntimeError("missing predecessor " + s)
    sync = c.read(c.BASE / "sync.json")
    h.git("merge-base", "--is-ancestor", sync["v3"], "HEAD")
    h.git("merge-base", "--is-ancestor", sync["merge"], "HEAD")
    if sync["v3"] != h.git("rev-parse", "HEAD", cwd=h.V3) or not h.released():
        raise RuntimeError("unverified handoff")


def worker(pid, cpu, stage):
    guard(pid, cpu, stage)
    if published(stage):
        return
    if not resources():
        raise RuntimeError("insufficient resources before admission")
    import torch

    torch.cuda.set_per_process_memory_fraction(0.88, 0)

    # Select the overlap dependency policy only in this one-shot child. Keep the
    # running controller's source manifest immutable. All split, freeze, feature,
    # reporting and remote-receipt checks use the unmodified experiment engine.
    def require(selected):
        if selected != stage:
            raise ValueError("worker cannot launch another stage")
        guard(pid, cpu, selected)

    h.require = require
    from suite4 import publish as p

    if p.require is not require:
        raise RuntimeError("unexpected publisher import order")
    c.run_stage(stage)
    # The CPU study writes result.json before reporting. Yield the checkout to
    # that publisher if it has entered its final section.
    other = c.BASE / "runs" / cpu / c.key_for(cpu) / "result.json"
    for _ in range(90):
        if not other.exists() or published(cpu):
            break
        time.sleep(2)
    else:
        raise RuntimeError("CPU publication outstanding")
    p.publish(stage)
    if not published(stage):
        raise RuntimeError("publication missing")
    print("peak reserved MiB", torch.cuda.max_memory_reserved() >> 20, flush=True)


if __name__ == "__main__":
    action, owner, study, *rest = sys.argv[1:]
    if action == "worker":
        worker(int(owner), study, rest[0])
    elif action == "probe":
        check_owner(int(owner), study, False)
        h.branch()
        if not resources():
            sys.exit(2)
    else:
        raise ValueError(action)
