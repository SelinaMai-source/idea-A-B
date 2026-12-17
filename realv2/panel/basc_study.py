"""One preregistered development panel and a conditional independent test."""

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from realv2.core import LAB, ROOT, SEEDS, digest, read, write

from . import cook
from .common import Job, average, seed_all
from .run import fingerprint, publish

BASE = LAB / "runs/04"
LOCK = BASE / "freeze.json"


def sources():
    fp = fingerprint("04")
    mdp = LAB / "src/overcooked/src/overcooked_ai_py/mdp"
    import hashlib

    for name in ("overcooked_env.py", "overcooked_mdp.py", "actions.py"):
        fp[name] = hashlib.sha256((mdp / name).read_bytes()).hexdigest()
    for name in (
        "realv2/panel/basc_math.py",
        "tests/test_basc_hvp_sign.py",
        "04_BASC/PROTOCOL_followup.md",
        "04_BASC/results/v2/gradient_probe.json",
    ):
        fp[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    return fp


def key_for(fp):
    return digest(json.dumps(fp, sort_keys=True))[:16]


def decision(fp):
    return {
        "key": key_for(fp),
        "sources": fp,
        "revision": 0,
        "removed": [],
        "seeds": list(SEEDS),
        "config": cook.CONFIG,
        "choice": read(BASE / "development.json").get("choice"),
        "dev_sha256": digest((BASE / "development.json").read_text()),
    }


def check_lock(job):
    fp = sources()
    if (
        job.seed not in SEEDS
        or job.key != key_for(fp)
        or job.rev
        or job.removed
        or not LOCK.exists()
        or read(LOCK) != decision(fp)
    ):
        raise RuntimeError("BASC test is locked")
    d = read(BASE / "development.json")["dev"][-1]
    if (
        d["failed"]
        or cook.gate(d["means"], d["sweep"])
        or tuple(read(LOCK)["choice"]) not in cook.GRID.values()
    ):
        raise RuntimeError("BASC dev gate failed")


def worker(job, layout, group, choice, block):
    if job.key != key_for(sources()):
        raise RuntimeError("Protocol changed")
    seed_all(job.seed)
    cook.run_layout(job, layout, group, choice, block)


def summary(curve):
    return {
        **curve[0],
        "long_horizon_reward": sum(r["reward"] for r in curve),
        **{
            f"cumulative_{i}": sum(r["reward"] for r in curve[:i])
            for i in range(1, cook.HORIZON + 1)
        },
        **{"final_ep_" + k: v for k, v in curve[-1].items()},
    }


def aggregate(job, choice):
    output = {}
    sweep = {}
    for m, budget in cook.specs():
        episodes = []
        layout_means = {}
        for layout in cook.LAYOUTS:
            obj = read(cook.cell(job, layout, m, budget) / "complete.json")
            chains = obj["records"]
            expected = {
                f"{h}-{r}-{s}-{i}"
                for h, r, s, i in product(
                    cook.HUMANS,
                    (0.2, 0.8),
                    (0, 1),
                    range(cook.CONFIG[job.phase + "_pairs"]),
                )
            }
            if (
                obj["choice"] != list(choice)
                or set(chains) != expected
                or len(obj["trace"]) != cook.CONFIG[job.phase]
                or any(len(v) != cook.HORIZON for v in chains.values())
            ):
                raise ValueError("Incomplete BASC cell")
            rows = [summary(v) for v in chains.values()]
            layout_means.update({layout + "/" + k: v for k, v in average(rows).items()})
            episodes.extend(rows)
        if budget == cook.PRIMARY:
            output[m] = {**average(episodes), **layout_means}
        if m in cook.CONSTRAINED:
            sweep.setdefault(m, {})[str(budget)] = average(episodes)
    write(job.folder / "metrics.json", output)
    return output, sweep


def jobs(phase, key):
    return [Job("04", phase, s, 0, (), key) for s in SEEDS]


def execute(batch, group, choice):
    job = batch[0]
    write(
        BASE / "progress.json",
        {
            "stage": "04",
            "phase": job.phase,
            "key": job.key,
            "group": group,
            "choice": choice,
            "status": "running",
        },
    )
    # Keep each shared population in one writer. Balance large layouts across processes.
    tasks = []
    for layout, j in product(
        sorted(cook.LAYOUTS, key=lambda l: l != "counter_circuit"), batch
    ):
        if group == "main" and not j.testing:
            blocks = {}
            for m, b in cook.specs():
                family = m.removesuffix("-Lag")
                k = "FCP" if family in ("COLE", "FCP") else family
                blocks.setdefault(k, []).append((m, b))
            tasks.extend(
                (j, layout, group, choice, tasks_) for tasks_ in blocks.values()
            )
            tasks.extend(
                (j, layout, "controls", choice, [(name, cook.PRIMARY)])
                for name in cook.CONTROLS
            )
        else:
            tasks.append((j, layout, group, choice, None))

    def pending(task):
        j, l, g, _, items = task
        return any(
            not (cook.cell(j, l, m, b) / "complete.json").exists()
            for m, b in (items or cook.work_items(g))
        )

    tasks = [t for t in tasks if pending(t)]
    if not tasks:
        return
    if group == "main":
        tasks.sort(key=lambda t: -len(t[4] or []))
    with ProcessPoolExecutor(max_workers=25, mp_context=mp.get_context("fork")) as pool:
        futures = [pool.submit(worker, *t) for t in tasks]
        for f in futures:
            f.result()


def selection(means):
    def order(m):
        row = means[m]
        return (
            max(0.0, row["drift"] - cook.PRIMARY),
            -row["long_horizon_reward"],
            -row["reward"],
            *cook.GRID[m],
        )

    return min(cook.GRID, key=order)


def auxiliary(batch, names):
    seeds = {}
    for m in names:
        seeds[m] = {}
        for j in batch:
            rows = []
            for layout in cook.LAYOUTS:
                src = read(cook.cell(j, layout, m, cook.PRIMARY) / "complete.json")
                if (
                    len(src["trace"]) != cook.CONFIG["dev"]
                    or len(src["records"]) != 12
                    or any(len(chain) != 5 for chain in src["records"].values())
                ):
                    raise ValueError("Incomplete auxiliary cell")
                rows.extend(summary(chain) for chain in src["records"].values())
            seeds[m][j.seed] = average(rows)
    return {"seeds": seeds, "means": {m: average(d.values()) for m, d in seeds.items()}}


def tune(key):
    from shutil import copytree

    batch = jobs("dev", key)
    execute(batch, "tune", None)
    grid = auxiliary(batch, cook.GRID)
    name = selection(grid["means"])
    choice = list(cook.GRID[name])
    file = BASE / key / "selection.json"
    result = dict(winner=name, choice=choice, **grid)
    if file.exists() and read(file) != json.loads(json.dumps(result)):
        raise ValueError("Selection changed")
    write(file, result)
    print("Selected", name, grid["means"][name], flush=True)
    for j, l in product(batch, cook.LAYOUTS):
        src = cook.cell(j, l, name, cook.PRIMARY)
        dest = cook.cell(j, l, cook.FULL, cook.PRIMARY)
        if not dest.exists():
            tmp = dest.with_suffix(".copy")
            copytree(src, tmp, dirs_exist_ok=True)
            tmp.replace(dest)
        if read(src / "complete.json") != read(dest / "complete.json"):
            raise ValueError("Selected row differs")
    return choice, grid


def panel(phase, key, choice):
    batch = jobs(phase, key)
    if phase == "test":
        for j in batch:
            check_lock(j)
    execute(batch, "main", choice)
    records = {j.seed: aggregate(j, choice) for j in batch}
    rows = {m: {s: x[m] for s, (x, _) in records.items()} for m in cook.METHODS}
    means = {m: average(v.values()) for m, v in rows.items()}
    sweep = {
        m: {
            str(b): average(points[m][str(b)] for _, points in records.values())
            for b in cook.BUDGETS
        }
        for m in cook.CONSTRAINED
    }
    return {
        "revision": 0,
        "removed": [],
        "seeds": rows,
        "means": means,
        "sweep": sweep,
        "sweep_seeds": {k: v[1] for k, v in records.items()},
        "failed": cook.gate(means, sweep),
    }


def run_study():
    fp = sources()
    key = key_for(fp)
    if (BASE / "done.json").exists():
        if read(BASE / "done.json")["key"] != key:
            raise RuntimeError("Completed study differs")
        return
    if LOCK.exists() and read(LOCK)["key"] != key:
        raise RuntimeError("Frozen protocol differs")
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, str(ROOT / "tests/test_basc_hvp_sign.py")], check=True
    )
    # Verify the actual training logs against the pinned source before creating BC policies.
    from realv2.setup.panel_audit import REV, blob

    for year in (2019, 2020):
        rel = f"src/human_aware_rl/static/human_data/cleaned/{year}_hh_trials_train.pickle"
        blob("overcooked_ai", REV, rel, LAB / "src/overcooked" / rel)
    for l in cook.LAYOUTS:
        from .kitchen import demonstrations

        demonstrations(l)
    choice, grid = tune(key)
    dev = panel("dev", key, choice)
    if sources() != fp:
        raise RuntimeError("Sources changed during dev")
    report = {
        "direction": "04_BASC",
        "choice": choice,
        "grid": grid,
        "controls": auxiliary(jobs("dev", key), cook.CONTROLS),
        "sources": fp,
        "dev": [dev],
        "protocol": cook.__doc__,
        "config": cook.CONFIG,
    }
    if LOCK.exists() and read(BASE / "development.json") != json.loads(
        json.dumps(report)
    ):
        raise RuntimeError("Development changed")
    write(BASE / "development.json", report)
    if dev["failed"]:
        if LOCK.exists():
            raise RuntimeError("Unexpected lock on dev failure")
        report["status"] = "negative dev, test locked"
    else:
        obj = decision(fp)
        if not LOCK.exists():
            write(LOCK, obj)
        test = panel("test", key, choice)
        report.update(
            test=test["seeds"],
            test_panel=test,
            test_failures=test["failed"],
            freeze=obj,
            status="locked 5-seed test",
        )
    if sources() != fp:
        raise RuntimeError("Protocol changed during evaluation")
    from .basc_report import statistics

    report["statistics"] = {
        phase: statistics(part)
        for phase, part in [("dev", dev)]
        + ([("test", test)] if "test" in report else [])
    }
    write(BASE / "report.json", report)
    publish("04", report)
    write(BASE / "done.json", {"key": key, "status": report["status"]})
    write(BASE / "progress.json", {"stage": "04", "status": report["status"]})
