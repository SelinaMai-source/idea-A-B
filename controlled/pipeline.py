"""Serialized evaluation, durable phase journal and fast-forward-only archival."""

import subprocess as sp
from datetime import datetime, timezone
from pathlib import Path
import time, os, sys, json

W = Path.cwd()
B = Path("/root/autodl-tmp")
SOURCE = Path(__file__).resolve().parents[1]
BRANCH = "12.12_v1"
ORIGIN = "git@github.com:SelinaMai-source/idea-A-B.git"
START = "d3416c259ec55b8ce8f495a47c83014e7f22204b"
V0 = "6d1202fa1e428874bc5f5ea1d16983bdae9edabc"
JOURNAL = B / "v1/controlled/phase.json"
PYTHON = sys.executable
ORDER = "02 04 06 07 10 05 08 03 09 01".split()
ROOT_REPORTS = ["SUMMARY_REPORT.md", "NEXT_STEP_AUDIT.md"]
FOLDERS = [next(W.glob(k + "_*")).name for k in ORDER]


def run(*cmd, **options):
    sp.run(cmd, check=True, **options)


def capture(*cmd):
    return sp.check_output(cmd, text=True).strip()


def git(*args):
    return capture("git", *args)


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def status(text):
    line = datetime.now(timezone.utc).isoformat() + " " + text
    print(line, flush=True)
    (B / "logs/controlled.status").write_text(line + "\n")


def archive_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    p = path.with_suffix(".tmp")
    p.write_text(json.dumps(data, indent=2) + "\n")
    p.replace(path)


def guard():
    check(
        W == B / "workdir" and git("branch", "--show-current") == BRANCH,
        "branch or checkout changed",
    )
    check(
        git("remote", "get-url", "--push", "origin") == ORIGIN
        and git("remote", "get-url", "origin") == ORIGIN,
        "changed origin",
    )
    check(git("rev-parse", "12.12_v0") == V0, "v0 changed")
    run("git", "merge-base", "--is-ancestor", START, "HEAD")


def sync():
    guard()
    head = git("rev-parse", "HEAD")
    for i in range(9):
        try:
            refs = sp.check_output(
                ["git", "ls-remote", "--heads", "origin", BRANCH, "12.12_v0"],
                text=True,
                timeout=90,
            )
            remote = {ref: sha for sha, ref in map(str.split, refs.splitlines())}
            check(remote.get("refs/heads/12.12_v0") == V0, "remote v0 drift")
            old = remote.get("refs/heads/" + BRANCH)
            check(old, "missing remote branch")
            if old == head:
                status("remote verified " + head)
                return
            check(
                sp.run(["git", "merge-base", "--is-ancestor", old, head]).returncode
                == 0,
                "remote diverged, never force push",
            )
            run("git", "push", "origin", head + ":refs/heads/" + BRANCH, timeout=240)
        except (sp.CalledProcessError, sp.TimeoutExpired) as e:
            print("git retry", i + 1, e, flush=True)
            time.sleep(min(10 * 2**i, 180))
    raise RuntimeError("could not verify incremental push")


def begin(phase):
    guard()
    current = git("rev-parse", "HEAD")
    if JOURNAL.exists():
        saved = json.loads(JOURNAL.read_text())
        if saved["head"] != current:
            check(
                git("rev-parse", "HEAD^") == saved["head"]
                and git("log", "-1", "--format=%s") == saved["message"],
                "unrecognized commit",
            )
            sync()
            JOURNAL.unlink()
        else:
            check(saved["phase"] == phase, "unfinished phase " + saved["phase"])
            return
    run("git", "diff", "--cached", "--quiet")
    if phase != "archive":
        run("git", "diff", "--quiet")
    msg = {
        "archive": "chore(v1): preserve measured historical evidence",
        "install": "feat(v1): schedule controlled evaluation and archive historical gates",
    }.get(phase, "feat(v1): complete 5-seed same-backbone ICML evaluation for " + phase)
    archive_json(JOURNAL, dict(head=current, phase=phase, message=msg))


def commit(paths):
    guard()
    saved = json.loads(JOURNAL.read_text())
    check(git("rev-parse", "HEAD") == saved["head"], "checkout moved")
    run("git", "add", "--", *paths)
    changed = git("diff", "--cached", "--name-only").splitlines()
    check(
        all(any(f == p or f.startswith(p + "/") for p in paths) for f in changed),
        "unrelated staged file",
    )
    check(
        not any(
            (W / f).is_symlink() or (W / f).stat().st_size > 48 * 2**20 for f in changed
        ),
        "unexpected artifact",
    )
    run("git", "diff", "--cached", "--check")
    run("git", "diff", "--quiet")
    if changed:
        run(
            "git",
            "-c",
            "user.name=Codex",
            "-c",
            "user.email=codex@openai.com",
            "commit",
            "-m",
            saved["message"],
            "--",
            *paths,
        )
    sync()
    JOURNAL.unlink()


def legacy():
    # Recovery only after every former writer has released its lock.
    status("historical queue released all locks")
    guard()
    if JOURNAL.exists() and json.loads(JOURNAL.read_text())["phase"] == "install":
        return
    if not (W / "reproduction/long_stella.json").exists():
        env = dict(os.environ, PYTHONPATH=str(W) + ":" + str(B / "v1/envs/tools"))
        run(
            PYTHON,
            "-m",
            "embodied_shared.v1",
            "reproduce",
            "--direction",
            "06",
            "--method",
            "stella",
            env=env,
        )
    generated = [
        "reproduction/long_stella.json",
        "reproduction/gpu_stella.json",
        "reproduction/long_version_audit.json",
        "reproduction/manifest.json",
        "reproduction/cifar_manifest.json",
        "REPRODUCTION_REPORT.md",
        *ROOT_REPORTS,
    ]
    for key in ["tent_wrn", "source", "norm", "tent_continual", "cotta"]:
        generated += [
            "reproduction/" + p + "_" + key + ".json" for p in ["gpu", "cifar"]
        ]
    for f in FOLDERS:
        generated += [f + "/REPORT_v1.md", f + "/config_v1.json"] + [
            f + "/results/" + s
            for s in [
                "metrics_v1.json",
                "stress_test_v1.json",
                "ablations_v1.json",
                "optimization_log_v1.md",
            ]
        ]
        generated += [
            str(p.relative_to(W)) for p in (W / f / "results").glob("plot_*_v1.png")
        ]
    if git("status", "--porcelain", "--", *generated) or JOURNAL.exists():
        begin("archive")
        run(PYTHON, "-m", "embodied_shared.v1.reports")
        run(PYTHON, "-m", "embodied_shared.v1.plots")
        generated += [
            str(p.relative_to(W))
            for f in FOLDERS
            for p in (W / f / "results").glob("plot_*_v1.png")
        ]
        commit(sorted({s for s in generated if (W / s).exists()}))
    else:
        sync()


def install():
    legacy()
    begin("install")
    status("archive historical designs and integrate CLI")
    run(PYTHON, str(SOURCE / "migrate.py"))
    run(PYTHON, "-m", "controlled.bootstrap")
    regression()
    commit(
        [
            "controlled",
            "historical_v1",
            "launch_controlled.sh",
            "launch_embodied.sh",
            "embodied_shared/v1/__main__.py",
            "embodied_shared/v1/protocol.py",
            "embodied_shared/v1/reports.py",
            "embodied_shared/tests/test_v1.py",
            *ROOT_REPORTS,
            *FOLDERS,
        ]
    )


def regression():
    run(PYTHON, "-m", "controlled", "sanity")
    run(
        PYTHON,
        "-m",
        "pytest",
        "-q",
        "controlled/tests",
        "embodied_shared/tests",
        *[x + "/tests" for x in FOLDERS],
        "--basetemp",
        str(B / "tmp/controlled-tests"),
    )


def free():
    return int(
        capture(
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        )
    )


def wait_gpu(minimum):
    for _ in range(180):
        n = free()
        if n >= minimum:
            return n
        time.sleep(10)
    raise RuntimeError("GPU remains occupied")


def loop():
    guard()
    if JOURNAL.exists():
        saved = json.loads(JOURNAL.read_text())
        if saved["phase"] == "install" and git("rev-parse", "HEAD") == saved["head"]:
            run(
                PYTHON, str(B / "v1/controlled_src/controlled/pipeline.py"), "--install"
            )
        elif git("rev-parse", "HEAD") != saved["head"]:
            begin(saved["phase"])
            if JOURNAL.exists():
                JOURNAL.unlink()
    sync()
    status("checking local data and model integrity")
    run(PYTHON, "-m", "controlled", "prepare")
    for k, f in zip(ORDER, FOLDERS):
        expected = "feat(v1): complete 5-seed same-backbone ICML evaluation for " + f
        if (
            git(
                "log",
                "--fixed-strings",
                "--grep=" + expected,
                "--format=%s",
                START + "..HEAD",
            )
            .splitlines()
            .count(expected)
        ):
            run(PYTHON, "-m", "controlled", "audit", "--direction", k)
            continue
        begin(f)
        status("evaluating " + f)
        before = wait_gpu(19000)
        for attempt in range(3):
            try:
                run(PYTHON, "-m", "controlled", "evaluate", "--direction", k)
                break
            except sp.CalledProcessError:
                if attempt == 2:
                    raise
                status("resuming " + f + " from checkpoints")
                time.sleep(20)
                wait_gpu(19000)
        after = wait_gpu(before - 256)
        archive_json(
            W / f / "results/gpu_v1.json",
            dict(before_free_MiB=before, after_free_MiB=after),
        )
        run(PYTHON, "-m", "controlled", "audit", "--direction", k)
        status("publishing " + f)
        commit([f, *ROOT_REPORTS])
    run(PYTHON, "-m", "controlled", "audit")
    regression()
    sync()
    status("all ten directions committed and verified")


if __name__ == "__main__":
    if sys.argv[1:] == ["--install"]:
        install()
    elif not sys.argv[1:]:
        loop()
    else:
        raise SystemExit("Use launch_controlled.sh")
