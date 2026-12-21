"""Only invoked after a complete passing screen. Keep math caches disjoint."""

import os
import subprocess
import sys
from pathlib import Path

from .infer import ENGINE, HOME, digest, read, save
from .math_ood import _approved_home
from .statistics import multi

SEEDS = (42, 123, 2026)


def math_base(seed):
    from .bench import INSTRUCTION, RESULTS, WORK, blocks, transfer
    from .execution import evaluate
    from .measure import BASE, summary

    root = WORK / "runs" / str(seed)
    lock = {
        "seed": seed,
        "executor": ENGINE,
        "instruction": INSTRUCTION,
        "program": BASE,
    }
    if (root / "Base/frozen.json").exists() and read(root / "Base/frozen.json") != lock:
        raise ValueError("math base drift")
    save(root / "Base/frozen.json", lock)
    parts = blocks(seed, 10)
    save(
        root / "fit-tasks.json",
        [{k: t[k] for k in ("id", "prompt")} for t in parts[0][0]],
    )
    save(root / "fit-scoring.json", parts[0][0])
    tasks = {
        "fit": parts[0][0],
        **{f"cert-{i}": c for i, (_, c) in enumerate(parts)},
        "ood": transfer(),
    }
    scores = {}
    for part, batch in tasks.items():
        rows = evaluate(BASE, batch, seed)
        save(root / "Base" / f"{part}.json", rows)
        scores[part] = summary(rows)
    folder = RESULTS / f"seed{seed}" / "Base"
    totals = {
        key: sum(p["totals"][key] for p in scores.values())
        for key in ("tokens", "seconds", "calls")
    }
    save(
        folder / "metrics.json",
        {
            "seed": seed,
            "metrics": scores,
            "overall_cost": totals,
            "task_order": {
                part: [t["id"] for t in group] for part, group in tasks.items()
            },
        },
    )
    (folder / "REPORT.md").write_text(
        f"# MATH Base · seed {seed}\n\nTrain-domain fit {scores['fit']['passed']}/24. Transfer {scores['ood']['passed']}/{scores['ood']['n']} on Counting & Probability and Geometry, levels 3–5. The scoring rule normalizes answer strings and can miss equivalent expressions.\n"
    )


def math_suite(seed):
    from .audit import audit
    from .bench import ACTIVE, RESULTS, WORK
    from .compare import compare
    from .report import report
    from .search import METHODS, search

    if not ACTIVE:
        raise RuntimeError("wrong benchmark process")
    math_base(seed)
    for name in METHODS:
        if not (WORK / "runs" / str(seed) / name / "frozen.json").is_file():
            search(name, seed)
        if not (RESULTS / f"seed{seed}" / name / "metrics.json").is_file():
            audit(name, seed)
        report(name, seed)
        print("MATH completed", seed, name, flush=True)
    report("all", seed)
    compare(seed, "MATH")


def aggregate(root, output, name):
    from .compare import write_report

    data = {seed: read(root / f"seed{seed}" / "phase2/metrics.json") for seed in SEEDS}
    if len({digest(v["task_ids"]) for v in data.values()}) != 1:
        raise RuntimeError("inconsistent transfer panels")
    stats = multi({s: v["paired"] for s, v in data.items()})
    folder = output / name
    save(
        folder / "metrics.json",
        {"statistics": stats, "seed_hashes": {s: digest(v) for s, v in data.items()}},
    )
    write_report(folder, stats, None, f"{name} · three additional seeds")


def main():
    _approved_home()
    root = Path(__file__).resolve().parent / "results"
    registered = read(root / "seed17/phase2/metrics.json")
    if (
        registered["gate"] != read(HOME / "runs/17/net_gain.json")
        or not registered["statistics"]["passed"]
    ):
        raise RuntimeError("screen mismatch")
    if len(sys.argv) > 1:
        seed = int(sys.argv[1])
        if seed not in SEEDS:
            raise ValueError(seed)
        math_suite(seed)
        return
    dest = root / "confirmatory"
    aggregate(root, dest, "MBPP-HumanEval")
    for seed in SEEDS:
        subprocess.run(
            [sys.executable, "-m", "cert_rsi.extension", str(seed)],
            env={**os.environ, "CERT_BENCHMARK": "math"},
            check=True,
        )
    aggregate(dest / "math", dest, "MATH")


if __name__ == "__main__":
    main()
