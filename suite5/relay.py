"""CPU-only handoff and branch-scoped publication. No ML imports while waiting."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT.parent / "v5"
PRIOR = ROOT.parent / "v4"
V4 = ROOT.parent / "workdir_v4"
BASELINE = "407c5f7507af3e9eb5bef15276b62467a929597f"
REF = "12.12_v5"
ORDER = {
    "03": "03_NG_CVaR_SI",
    "11": "11_CERT_RSI",
    "05": "05_A_DOS",
    "10": "10_LC_NBA",
}
GPU_STAGES = frozenset(("11", "05", "10"))
PREVIOUS = {
    **ORDER,
    "12": "12_COEVOL_VERIF",
    "13": "13_META_EXP_RSI",
    "14": "14_REGIME_RSI",
    "15": "15_MICRO_SKILL_RSI",
}
SKIP = "08_DR_CR/results/skipped_v4.json"
SUMMARY = ("SUMMARY_REPORT_v4.md", "ICML2027_MASTER_RANKING.md", "PROVENANCE_v4.md")


def git(*args, cwd=None):
    return subprocess.check_output(
        ["git", *args], cwd=cwd or ROOT, text=True, timeout=180
    ).strip()


def remote(branch):
    line = git("ls-remote", "--exit-code", "origin", "refs/heads/" + branch)
    sha, ref = line.split()
    if ref != "refs/heads/" + branch:
        raise ValueError("ref mismatch")
    return sha


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def atomic(path, text):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("w") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def write(path, data):
    atomic(path, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def branch():
    if git("branch", "--show-current") != REF:
        raise RuntimeError("v5 worktree required")
    git("merge-base", "--is-ancestor", BASELINE, "HEAD")
    if git(
        "diff",
        "--name-only",
        BASELINE,
        "--",
        "04_BASC",
        "06_WHI_MEM",
        "suite4",
        "run_v4.sh",
    ):
        raise RuntimeError("inherited protocol changed")


def committed(root, head, rel):
    p = root / rel
    if (
        p.is_symlink()
        or not p.is_file()
        or git("hash-object", rel, cwd=root)
        != git("rev-parse", head + ":" + rel, cwd=root)
    ):
        raise ValueError("unverified artifact " + rel)


def prior_head():
    # Do not open either lock until the v4 supervisor records a successful exit.
    words = (PRIOR / "logs/queue.status").read_text().split()
    if "stage=finished" not in words or "exit=0" not in words:
        return None
    with (PRIOR / "queue.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if (PRIOR / "logs/queue.status").read_text().split() != words:
            return None
        if git("branch", "--show-current", cwd=V4) != "12.12_v4":
            return None
        head = git("rev-parse", "HEAD", cwd=V4)
        git("merge-base", "--is-ancestor", BASELINE, head)
        for s, name in PREVIOUS.items():
            entry = read(PRIOR / "runs" / s / "published.json")
            rel = name + "/results/metrics_v4.json"
            if sha(V4 / rel) != entry["sha256"]:
                return None
            committed(V4, head, rel)
            committed(V4, entry["commit"], rel)
            git("merge-base", "--is-ancestor", entry["commit"], head)
        # 08 has no metric. The decision must identify precisely the published
        # study 15 that completed the v4 run. Missing data alone never releases v5.
        prior15 = read(PRIOR / "runs/15/published.json")
        if (PRIOR / "runs/08/published.json").exists() or (
            V4 / "08_DR_CR/results/metrics_v4.json"
        ).exists():
            return None
        if not (V4 / SKIP).is_file():
            return None
        record = read(V4 / SKIP)
        required = {
            "stage": "08",
            "version": "v4",
            "status": "skipped",
            "after": "15",
            "after_sha256": prior15["sha256"],
            "after_commit": prior15["commit"],
            "next_branch": REF,
            "next": list(ORDER),
            "retired": ["12", "13", "14"],
        }
        if record.get("test_locked") is not True or any(
            record.get(k) != v for k, v in required.items()
        ):
            return None
        committed(V4, head, SKIP)
        for rel in SUMMARY:
            committed(V4, head, rel)
        return head if remote("12.12_v4") == head else None


def wait():
    branch()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("watcher requires hidden GPU")
    last = None
    while True:
        try:
            h = prior_head()
            if h:
                path = STORE / "release.json"
                value = {"v4": h, "v5_base": BASELINE}
                if path.exists() and read(path) != value:
                    raise RuntimeError("prior release changed")
                if not path.exists():
                    write(path, value)
                print("verified v4", h, flush=True)
                return
            reason = (PRIOR / "logs/queue.status").read_text().strip()
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
            reason = type(e).__name__ + " while verifying prior artifacts"
        if reason != last:
            print(
                "waiting for 15, verified 08 skip and v4 shutdown",
                reason,
                flush=True,
            )
            last = reason
        time.sleep(5)


def guard(stage):
    branch()
    if stage not in (*ORDER, "summary"):
        raise ValueError(stage)
    parent = os.getppid()
    if os.environ.get("V5_SUPERVISOR") != str(parent):
        raise RuntimeError("use the v5 supervisor")
    locks = [(7, STORE / "queue.lock")]
    if stage in GPU_STAGES:
        locks.append((8, ROOT.parent / "v2/gpu.lock"))
    elif os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU stage requires hidden GPU")
    for num, path in locks:
        fd = Path("/proc", str(parent), "fd", str(num))
        if (
            not fd.samefile(path)
            or "FLOCK  ADVISORY  WRITE"
            not in Path("/proc", str(parent), "fdinfo", str(num)).read_text()
        ):
            raise RuntimeError("exclusive supervisor lock missing")
    released = read(STORE / "release.json")
    if (
        not released.get("v4")
        or released["v4"] != prior_head()
        or released["v5_base"] != BASELINE
    ):
        raise RuntimeError("v4 handoff does not verify")
    for s in ORDER:
        if s == stage:
            break
        receipt(s, required=True)


def receipt(stage, required=False):
    file = STORE / "runs" / stage / "published.json"
    if not required and not file.exists():
        return None
    meta = read(file)
    git("merge-base", "--is-ancestor", meta["commit"], "HEAD")
    for rel, expected in meta["files"].items():
        if sha(ROOT / rel) != expected:
            raise ValueError("changed receipt " + rel)
        committed(ROOT, meta["commit"], rel)
    for rel in ("REPORT_v5.md", "results/metrics_v5.json"):
        if ORDER[stage] + "/" + rel not in meta["files"]:
            raise ValueError("incomplete receipt")
    return meta


def push(files, title):
    branch()
    names = []
    for f in files:
        rel = f.resolve().relative_to(ROOT)
        if (
            f.is_symlink()
            or f != ROOT / rel
            or not f.is_file()
            or f.stat().st_size >= 50_000_000
            or f.suffix not in {".md", ".json", ".png"}
            or not (
                str(rel)
                in {
                    "PROVENANCE_v5.md",
                    "SUMMARY_REPORT_v5.md",
                    "ICML2027_V5_VERDICT.md",
                }
                or (
                    rel.parts[0] in ORDER.values()
                    and (
                        rel.parts[1:] == ("REPORT_v5.md",)
                        or (
                            len(rel.parts) == 3
                            and rel.parts[1] == "results"
                            and f.stem.endswith("_v5")
                        )
                    )
                )
            )
        ):
            raise ValueError("unexpected publication file " + str(f))
        names.append(str(rel))
    git("add", "--", *names)
    git("diff", "--cached", "--check", "--", *names)
    if git("diff", "--cached", "--name-only", "--", *names):
        git(
            "-c",
            "user.name=Codex",
            "-c",
            "user.email=codex@openai.com",
            "commit",
            "--only",
            "-m",
            title,
            "--",
            *names,
        )
    git("push", "origin", "HEAD:refs/heads/" + REF)
    head = git("rev-parse", "HEAD")
    if head != remote(REF):
        raise RuntimeError("v5 push unconfirmed")
    for f in names:
        committed(ROOT, head, f)
    return head


def ready(stage):
    guard(stage)
    if stage == "summary":
        return
    if shutil.disk_usage(STORE).free < 12 * 2**30:
        raise RuntimeError("less than 12 GiB of free storage")
    if stage in GPU_STAGES:
        # Invoked with visibility disabled and only after both locks are acquired.
        values = subprocess.check_output(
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
        if int(values.strip()) < 22000:
            raise RuntimeError("insufficient free device memory")


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        for stage in (*ORDER, "summary"):
            print(stage, "gpu" if stage in GPU_STAGES else "cpu")
    elif sys.argv[1] == "wait":
        wait()
    else:
        ready(sys.argv[1])
