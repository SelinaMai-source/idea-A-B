"""Seed-42 development screen before any additional seed or test job."""

import hashlib
import json
import os
import sys
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .core import ROOT, LAB, SEEDS, read, write, digest
from .panel import run as panel
from .panel.common import Job, average, seed_all
from .inference import summary

ORDER = ("03", "05", "06", "08")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def verify_branch():
    if git("branch", "--show-current") != "12.12_v2":
        raise RuntimeError("Wrong branch")
    if git(
        "diff",
        "--name-only",
        "ded18c1",
        "--",
        "04_BASC",
        "10_LC_NBA/results/interim_v2",
        "10_LC_NBA/legacy_rank8",
    ):
        raise RuntimeError("Frozen paths changed")


def commit(files, message):
    verify_branch()
    paths = []
    for p in files:
        if not p.is_file() or p.is_symlink() or p.stat().st_size >= 50_000_000:
            raise ValueError(p)
        paths.append(str(p.relative_to(ROOT)))
    git("add", "--", *paths)
    if git("diff", "--cached", "--name-only", "--", *paths):
        git(
            "-c",
            "user.name=Codex",
            "-c",
            "user.email=codex@openai.com",
            "commit",
            "--only",
            "-m",
            message,
            "--",
            *paths,
        )
    git("push", "origin", "HEAD:refs/heads/12.12_v2")
    if git("ls-remote", "origin", "refs/heads/12.12_v2").split()[0] != git(
        "rev-parse", "HEAD"
    ):
        raise RuntimeError("Unverified remote")


def sources(stage):
    return {
        **panel.fingerprint(stage),
        "screening.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def smoke_fail(stage, alg, means):
    if stage in ("03", "05"):
        return alg.gate(means, [])
    if stage == "06":
        return [
            m + " mean QA"
            for m in ("No-Index", "RAG-Rank")
            if means[alg.FULL]["qa"] <= means[m]["qa"]
        ]
    if stage == "08":
        failed = (
            []
            if means[alg.FULL]["sr5"] > means["Outcome-Only"]["sr5"]
            else ["Outcome-Only"]
        )
        if min(m["train_variation"] for m in means.values()) < 1:
            failed.append("No return variation")
        if min(m["has_pairs"] for m in means.values()) < 1:
            failed.append("No preference pairs")
        return failed
    raise ValueError(stage)


class RiskJob(Job):
    def event(self, task):
        write(
            self.folder / "progress" / (task.split(" ")[0] + ".json"),
            dict(task=task, seed=self.seed, revision=self.rev),
        )
        print(self.seed, task, flush=True)


def risk_cell(args):
    from .panel import risk

    job, task, level, names = args
    seed_all(job.seed)
    env = risk.World(task)
    try:
        return task, level, {m: risk.solve(job, env, task, level, m) for m in names}
    finally:
        env.close()


def risk_smoke(job):
    from .panel import risk

    j = RiskJob(job.stage, job.phase, job.seed, job.rev, (), job.key)
    names = (risk.FULL, "PPO-Lagrangian", "CVaR-no-Gate")
    cells = [(j, t, l, names) for t in risk.TASKS for l in risk.NOISE]
    with ProcessPoolExecutor(
        max_workers=min(12, int(os.getenv("RISK_WORKERS", "10")))
    ) as pool:
        results = list(pool.map(risk_cell, cells))
    return {
        m: {
            **average(d[m] for _, _, d in results),
            **{f"{t}/{l}/{k}": v for t, l, d in results for k, v in d[m].items()},
        }
        for m in names
    }


def evaluate(job, smoke=False):
    key = digest(json.dumps(sources(job.stage), sort_keys=True))[:16]
    if job.key != key:
        raise RuntimeError("Source drift")
    if smoke:
        if job.seed != SEEDS[0] or job.testing:
            raise RuntimeError("Invalid smoke")
    else:
        authorization = read(job.base / key / f"r{job.rev}-smoke.json")
        if (
            authorization["failed"]
            or authorization["key"] != job.key
            or authorization["seed"] != SEEDS[0]
        ):
            raise RuntimeError("Unapproved development expansion")
    if job.testing:
        lock = read(job.base / "freeze.json")
        if lock != dict(key=key, revision=job.rev, removed=[], seeds=list(SEEDS)):
            raise RuntimeError("Invalid freeze")
    if job.seed not in SEEDS or job.phase not in ("test", "dev"):
        raise ValueError(job)
    dest = job.folder / (
        "smoke.json" if smoke and job.stage in ("03", "08") else "metrics.json"
    )
    if dest.is_file():
        return read(dest)
    alg = panel.module(job.stage)
    job.event("smoke" if smoke else "full")
    seed_all(job.seed)
    if job.stage == "03" and smoke:
        values = risk_smoke(job)
    elif job.stage == "08":
        values = alg.run(job, smoke=smoke)
    else:
        values = alg.run(job)
    for data in values.values():
        average([data])
    write(dest, values)
    return read(dest)


def batch(stage, key, phase, rev):
    # One fresh process per seed avoids holding prior Qwen objects on the GPU.
    data = {}
    for seed in SEEDS:
        j = Job(stage, phase, seed, rev, (), key)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "realv2.screening",
                "worker",
                stage,
                phase,
                str(seed),
                str(rev),
                key,
            ],
            check=True,
        )
        data[seed] = read(j.folder / "metrics.json")
    return {m: {s: x[m] for s, x in data.items()} for m in data[SEEDS[0]]}


def entry(rev, rows, failed):
    return dict(
        revision=rev,
        removed=[],
        seeds=rows,
        means={m: average(x.values()) for m, x in rows.items()},
        failed=failed,
    )


def run(stage):
    verify_branch()
    if stage not in ORDER:
        raise ValueError(stage)
    name = panel.ORDER[stage][0]
    base = LAB / "runs" / stage
    fp = sources(stage)
    key = digest(json.dumps(fp, sort_keys=True))[:16]
    if (base / "done.json").exists():
        if read(base / "done.json")["key"] != key:
            raise RuntimeError("Different completed study")
        return
    lock = base / "freeze.json"
    if lock.exists() and read(lock)["key"] != key:
        raise RuntimeError("Changed frozen protocol")
    if stage in ("05", "06", "08"):
        from .setup.panel_audit import main

        main()
    alg = panel.module(stage)
    report = dict(
        direction=name,
        sources=fp,
        dev=[],
        smoke=[],
        protocol=alg.__doc__,
        screen_protocol=True,
    )
    for rev in range(3):
        j = Job(stage, "dev", SEEDS[0], rev, (), key)
        if stage == "03":
            vals = evaluate(j, True)
        else:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "realv2.screening",
                    "smoke",
                    stage,
                    "dev",
                    str(SEEDS[0]),
                    str(rev),
                    key,
                ],
                check=True,
            )
            vals = read(j.folder / ("smoke.json" if stage == "08" else "metrics.json"))
        fail = smoke_fail(stage, alg, vals)
        check = dict(key=key, revision=rev, seed=j.seed, failed=fail, metrics=vals)
        write(base / key / f"r{rev}-smoke.json", check)
        report["smoke"].append(check)
        print("smoke", stage, rev, len(fail), "failed checks", flush=True)
        if fail:
            report["dev"].append(
                entry(rev, {m: {j.seed: v} for m, v in vals.items()}, fail)
            )
        else:
            rows = batch(stage, key, "dev", rev)
            fail = alg.gate({m: average(v.values()) for m, v in rows.items()}, [])
            report["dev"].append(entry(rev, rows, fail))
        write(base / "development.json", report)
        if not fail or "No return variation" in fail:
            break
    if fail:
        if lock.exists():
            raise RuntimeError("Frozen evaluation already exists")
        report["status"] = (
            "negative single-seed smoke, test locked"
            if check["failed"]
            else "negative development, test locked"
        )
    else:
        decision = dict(key=key, revision=rev, removed=[], seeds=list(SEEDS))
        if lock.exists() and read(lock) != decision:
            raise RuntimeError("Frozen decision changed")
        write(lock, decision)
        test = batch(stage, key, "test", rev)
        jobs = [Job(stage, "test", s, rev, (), key) for s in SEEDS]
        report.update(
            freeze=decision,
            test=test,
            status="locked 5-seed test",
            test_failures=alg.gate(
                {m: average(v.values()) for m, v in test.items()}, []
            ),
        )
        report["statistics"] = (
            alg.paired_test(jobs)
            if stage == "08"
            else summary(test, alg.FULL, alg.BASELINES, alg.METRICS)
        )
        if stage == "06":
            report["paired_question_sensitivity"] = alg.question_intervals(jobs)
    if stage == "08":
        report["examples"] = alg.examples(
            Job(stage, "test" if "test" in report else "dev", SEEDS[0], rev, (), key)
        )
    write(base / "report.json", report)
    panel.publish(stage, report)
    write(base / "done.json", dict(status=report["status"], key=key))
    write(base / "progress.json", dict(stage=stage, status=report["status"]))


def finalize():
    from .audit_reports import check

    rows = []
    candidates = []
    for stage in ("10", *ORDER):
        name = "10_LC_NBA" if stage == "10" else panel.ORDER[stage][0]
        base = LAB / ("lcgp" if stage == "10" else "runs/" + stage)
        d = read(base / "done.json")
        if not check(name):
            raise RuntimeError(name)
        series = read(ROOT / name / "results/v2/series.json")
        if d["status"] != series["status"]:
            raise RuntimeError(name)
        rows.append(
            f"| [{name}]({name}/REPORT.md) | {d['status']} | {len(series.get('smoke', []))} |"
        )
        if "test" in series and not series["test_failures"]:
            candidates.append(name)
    table = (
        "| Direction | Outcome | Policy smoke rounds |\n|---|---|---:|\n"
        + "\n".join(rows)
    )
    files = [ROOT / "SUMMARY_REPORT_v2.md", ROOT / "ICML2027_PAPER_CANDIDATES.md"]
    files[0].write_text(
        "# Development and locked evaluations\n\n04_BASC remains frozen. Single-seed screens are exploratory.\n\n"
        + table
        + "\n"
    )
    files[1].write_text(
        "# ICML 2027 evidence review\n\nOnly directions passing the locked component checks enter this shortlist. Independent replication and review of corrected comparisons are still needed.\n\n"
        + (", ".join(candidates) or "No direction cleared the locked checks.")
        + "\n\n"
        + table
        + "\n"
    )
    commit(files, "docs(v2): summarize completed screens and locked evaluations")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in ("worker", "smoke"):
        stage, phase, seed, rev, key = sys.argv[2:]
        evaluate(Job(stage, phase, int(seed), int(rev), (), key), mode == "smoke")
    elif mode == "summary":
        finalize()
    else:
        run(mode)
