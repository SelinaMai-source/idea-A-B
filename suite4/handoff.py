"""No compute until every predecessor has a verified remote receipt."""

import fcntl
import os
import subprocess
import time

from .core import BASE, DIRS, ROOT, hashfile, read, write

ARCHIVE = "4444ceb64aeb4092a9b324f428f7eed750f468bb"
V3 = ROOT.parent / "workdir_v3"
PRIOR = BASE.parent / "v3"


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], text=True, cwd=cwd or ROOT).strip()


V3_STAGES = ("03", "05", "10", "08")
INTERIM = "08_DR_CR/results/interim_v3.json"


def verified_pause(head):
    """Only the published v3 development pause can replace the final 08 receipt."""
    root = PRIOR / "runs" / "08"
    receipt = read(root / "paused.json")
    record = read(V3 / INTERIM)
    if not (
        receipt["commit"] == head
        and receipt["sha256"] == hashfile(V3 / INTERIM)
        and git("hash-object", INTERIM, cwd=V3)
        == git("rev-parse", head + ":" + INTERIM, cwd=V3)
        and record["stage"] == "08"
        and record["version"] == "v3"
        and record["status"] == "paused"
        and record["phase"] == "dev"
        and record["seed"] == 17
        and record["test_locked"] is True
        and record["key"] == receipt["key"]
        and not (root / "published.json").exists()
    ):
        return False
    run = (root / record["key"]).resolve()
    checkpoint = record["checkpoint"]
    path = (run / checkpoint["path"]).resolve()
    return (
        run.parent == root.resolve()
        and path.is_relative_to(run)
        and checkpoint["replayed_exactly"] is True
        and checkpoint["actions"] == len(read(path)) > 0
        and hashfile(path) == checkpoint["sha256"]
        and hashfile(root / "paused-files.json") == checkpoint["local_manifest_sha256"]
        and not (run / "freeze.json").exists()
        and not (run / "result.json").exists()
    )


def released():
    try:
        with (PRIOR / "queue.lock").open("r") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            status = (PRIOR / "logs/queue.status").read_text().split()
            paused = "stage=paused" in status and "study=08" in status
            if not paused and not ("stage=finished" in status and "exit=0" in status):
                return False
            head = git("rev-parse", "HEAD", cwd=V3)
            if git("branch", "--show-current", cwd=V3) != "12.12_v3":
                return False
            if paused and (f"commit={head}" not in status or not verified_pause(head)):
                return False
            return verified_predecessors(head, paused)
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        subprocess.CalledProcessError,
    ):
        return False


def verified_predecessors(head, paused):
    for s in V3_STAGES[:-1] if paused else V3_STAGES:
        receipt = read(PRIOR / "runs" / s / "published.json")
        path = V3 / DIRS[s] / "results/metrics_v3.json"
        if hashfile(path) != receipt["metrics_sha256"]:
            return False
        rel = str(path.relative_to(V3))
        if git("hash-object", rel, cwd=V3) != git(
            "rev-parse", head + ":" + rel, cwd=V3
        ):
            return False
        if git("rev-parse", receipt["commit"] + ":" + rel, cwd=V3) != git(
            "rev-parse", head + ":" + rel, cwd=V3
        ):
            return False
        git("merge-base", "--is-ancestor", receipt["commit"], head, cwd=V3)
    documents = ["PROVENANCE_v3.md"]
    if not paused:
        documents.extend(["ICML2027_FINAL_SELECTION.md", "SUMMARY_REPORT_v3.md"])
    for name in documents:
        git("cat-file", "-e", head + ":" + name, cwd=V3)
    return git("ls-remote", "origin", "refs/heads/12.12_v3").split()[0] == head


def branch():
    if git("branch", "--show-current") != "12.12_v4" or git(
        "diff", "--name-only", ARCHIVE, "--", "04_BASC", "06_WHI_MEM"
    ):
        raise RuntimeError("branch or archive mismatch")


def confirmed(ref):
    return git("ls-remote", "origin", "refs/heads/" + ref).split()[0] == git(
        "rev-parse", "HEAD"
    )


def synchronize():
    branch()
    while not released():
        time.sleep(90)
    if (BASE / "sync.json").exists():
        sync = read(BASE / "sync.json")
        if sync["v3"] == git("rev-parse", "HEAD", cwd=V3):
            git("merge-base", "--is-ancestor", sync["merge"], "HEAD")
            git("merge-base", "--is-ancestor", sync["v3"], sync["merge"])
            return
    if git("status", "--porcelain"):
        raise RuntimeError("uncommitted inputs")
    git("fetch", "origin", "12.12_v3")
    h = git("rev-parse", "FETCH_HEAD")
    if h != git("rev-parse", "HEAD", cwd=V3):
        raise RuntimeError("unexpected upstream")
    git(
        "-c",
        "user.name=Codex",
        "-c",
        "user.email=codex@openai.com",
        "merge",
        "--no-edit",
        "--no-ff",
        h,
    )
    branch()
    git("push", "origin", "HEAD:refs/heads/12.12_v4")
    if not confirmed("12.12_v4"):
        raise ValueError("remote sync")
    write(BASE / "sync.json", {"v3": h, "merge": git("rev-parse", "HEAD")})


def require(stage):
    branch()
    if stage not in (*DIRS, "summary"):
        raise ValueError("unknown stage")
    parent = os.getppid()
    if os.environ.get("RSI_ENGINE") != str(parent):
        raise RuntimeError("use run_v4.sh for locked execution")
    for fd, path in [(7, BASE / "queue.lock"), (8, BASE.parent / "v2/gpu.lock")]:
        handle = f"/proc/{parent}/fd/{fd}"
        if not os.path.samefile(handle, path):
            raise RuntimeError("unexpected supervisor")
        with path.open("r") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            raise RuntimeError("supervisor lock missing")
    info = read(BASE / "sync.json")
    git("merge-base", "--is-ancestor", info["v3"], "HEAD")
    git("merge-base", "--is-ancestor", info["merge"], "HEAD")
    if not released():
        raise RuntimeError("v3 has not released its final results")
    if info["v3"] != git("rev-parse", "HEAD", cwd=V3):
        raise RuntimeError("v3 moved")
    for s, name in DIRS.items():
        if s == stage:
            break
        r = read(BASE / "runs" / s / "published.json")
        if r["sha256"] != hashfile(ROOT / name / "results/metrics_v4.json"):
            raise ValueError("predecessor drift")
        git("merge-base", "--is-ancestor", r["commit"], "HEAD")


def push(files, title):
    branch()
    names = []
    for f in files:
        if (
            f.is_symlink()
            or not f.is_file()
            or f.stat().st_size >= 50_000_000
            or f.suffix not in [".json", ".png", ".md"]
        ):
            raise ValueError(f)
        names.append(str(f.relative_to(ROOT)))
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
    git("push", "origin", "HEAD:refs/heads/12.12_v4")
    if not confirmed("12.12_v4"):
        raise ValueError("unconfirmed publication")
    return git("rev-parse", "HEAD")


if __name__ == "__main__":
    synchronize()
