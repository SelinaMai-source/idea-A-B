"""Public, reproducible summaries without model answers or benchmark test strings."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .base import provenance
from .data import MBPP, SOURCES, _records, load_humaneval, split_mbpp
from .infer import HOME, digest, read, save
from .measure import summary
from .sandbox import run_tests

RESULTS = Path(__file__).resolve().parent / "results"


def reference_checks(seed, tasks):
    """Recheck the exact fit and certification tasks used by each expansion seed."""
    if not (HOME / "logs/sandbox-audit.json").exists():
        from .reference import check

        check()
    original = read(HOME / "logs/sandbox-audit.json")
    if seed == 17:
        return original
    fixed = original["HumanEval"]
    if fixed["passed"] != 164 or fixed["failed"]:
        raise RuntimeError("incomplete common HumanEval reference audit")
    panel = tasks["fit"] + [t for i in range(10) for t in tasks[f"cert-{i}"]]
    identifiers = [t["id"] for t in panel]
    if len(panel) != 664 or len(set(identifiers)) != 664:
        raise ValueError("invalid seed-specific MBPP panel")
    refs = {f"MBPP/{r['task_id']}": r["code"] for r in _records(MBPP)}

    def check(task):
        return run_tests(refs[task["id"]], task["tests"], timeout=3.0)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(check, panel))
    failed = {
        key: result["status"]
        for key, result in zip(identifiers, results, strict=True)
        if not result["passed"]
    }
    audit = {
        "MBPP": {
            "seed": seed,
            "task_order_sha256": digest(identifiers),
            "source_sha256": SOURCES[MBPP]["sha256"],
            "passed": len(panel) - len(failed),
            "failed": failed,
        },
        "HumanEval": fixed,
    }
    save(HOME / "logs" / f"sandbox-audit-seed{seed}.json", audit)
    if failed:
        raise RuntimeError(f"seed {seed} failed {len(failed)} MBPP reference checks")
    return audit


def generate(seed=17):
    folder = HOME / "runs" / str(seed) / "Base"
    assert read(folder / "frozen.json") == provenance()
    metrics = read(folder / "metrics.json")
    splits = split_mbpp(seed, 10)
    tasks = {
        "fit": splits[0][0],
        **{f"cert-{i}": c for i, (_, c) in enumerate(splits)},
        "ood": load_humaneval(),
    }
    raw = {k: read(folder / f"{k}.json") for k in tasks}
    for k, v in raw.items():
        assert summary(v) == metrics[k]
        assert [r["task_id"] for r in v] == [t["id"] for t in tasks[k]]
        assert all(r["calls"] == 1 and r["output_tokens"] <= 384 for r in v)
    cert = [r for k, v in raw.items() if k.startswith("cert-") for r in v]
    allrows = [row for values in raw.values() for row in values]
    assert len(allrows) == 828 and len({r["task_id"] for r in allrows}) == 828
    manifest = read(HOME / "data/manifest.json")
    audit = reference_checks(seed, tasks)
    assert audit["MBPP"]["passed"] == 664 and audit["HumanEval"]["passed"] == 164
    data = {
        "protocol": f"seed{seed}-code-v1",
        "seed": seed,
        "stage": "1",
        "method": "Base",
        "frozen": provenance(),
        "inputs": manifest,
        "reference_checks": audit,
        "metrics": metrics,
        "cert_pooled": summary(cert),
        "overall_cost": summary(allrows)["totals"],
        "regressive_edit_rate": None,
        "edits": 0,
        "task_order": {k: [t["id"] for t in group] for k, group in tasks.items()},
        "attempts": {
            k: [
                {
                    f: r[f]
                    for f in (
                        "task_id",
                        "passed",
                        "status",
                        "input_tokens",
                        "output_tokens",
                        "truncated",
                    )
                }
                for r in v
            ]
            for k, v in raw.items()
        },
    }
    dest = RESULTS / f"seed{seed}" / "Base"
    save(dest / "metrics.json", data)
    lines = [
        "# Base · Qwen2.5-7B-Instruct",
        "",
        f"Stage 1 · Seed {seed} · Frozen zero-shot baseline",
        "",
        "| Split | Passed | Pass@1 | Mean tokens | Timeouts | Format failures | Restricted |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in [
        ("MBPP fit", metrics["fit"]),
        ("MBPP certification, pooled", data["cert_pooled"]),
        ("HumanEval transfer", metrics["ood"]),
    ]:
        st = m["status"]
        lines.append(
            f"| {name} | {m['passed']}/{m['n']} | {m['pass_at_1']:.2%} | {m['avg_tokens']:.1f} | {st.get('timeout', 0)} | {st.get('format', 0)} | {st.get('restricted', 0)} |"
        )
    cost = data["overall_cost"]
    lines += [
        "",
        f"Across all splits, {cost['calls']:,} single attempts used {cost['input_tokens']:,} input and {cost['output_tokens']:,} output tokens. Summed batch generation time was {cost['seconds']:.1f} seconds on one RTX 4090 D. Mean token counts include inputs and completions. Base has no edits, so its regression rate is undefined.",
        "",
        "The model ran locally with BF16 weights, SDPA and greedy decoding, capped at 384 new tokens per call. We scored the last fenced Python block, or the entire response when unfenced. The restricted interpreter ran the original assertions with a three-second wall limit. All 828 official reference solutions passed the interpreter audit. Unsupported operations in generated solutions count as failures. The JSON format-rate field groups restricted and malformed programs. The table separates them.",
        "",
        "The [MBPP corpus](https://github.com/google-research/google-research/tree/master/mbpp) contributes 24 fixed fit tasks and ten disjoint blocks of 64 certification tasks. Fit comes from the official train partition. Certification also uses tasks from the original validation and test partitions because train alone has only 374 tasks. These scores describe the search benchmark. Only [HumanEval](https://github.com/openai/human-eval) serves as cross-benchmark transfer. Base was frozen before transfer evaluation. The protocols cannot exclude pretraining contamination.",
        "",
        "The [machine-readable record](metrics.json) includes task order, individual outcomes, error counts, costs, checksums, generation settings and all ten certification blocks. Model outputs, test cases and weights remain outside Git.",
        "",
    ]
    if seed != 17:
        lines += [
            (
                f"The interpreter audit for seed {seed} ran all 664 official MBPP solutions "
                "on this seed's fit and certification tasks. The 164 HumanEval tasks are "
                "identical across seeds and use the shared reference audit."
            ),
            "",
        ]
    (dest / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines[:10]))


if __name__ == "__main__":
    generate()
