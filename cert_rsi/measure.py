"""Scoring is separate from proposal generation. Tests never enter model prompts."""

import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from . import base, sandbox
from .data import load_humaneval, split_mbpp
from .infer import CODE, HOME, digest, read, save
from .math_adapter import ACTIVE, INSTRUCTION, PILOT

if ACTIVE:
    CODE = INSTRUCTION
BASE_CODE = "def solve(task):\n    return llm(" + repr(CODE + "\n\n") + " + task)\n"
BASE = {
    "id": digest(BASE_CODE)[:20],
    "code": BASE_CODE,
    "description": "Zero-shot math" if ACTIVE else "Zero-shot Python implementation",
    "parent": None,
    "round": 0,
    "optimizer_tokens": 0,
    "optimizer_seconds": 0.0,
}
# Common budget for every searcher and every admission rule.
LIMIT = 1024 if PILOT else 384
CALLS = 5


def extract(text):
    blocks = re.findall(
        r"```(?:python|py)?[ \t]*\r?\n(.*?)```", text, flags=re.IGNORECASE | re.DOTALL
    )
    return (blocks[-1] if blocks else text).strip()


def score_output(task, raw):
    code = extract(raw["text"])
    if raw.get("workflow_status", "ok") != "ok":
        result = {"passed": False, "status": raw["workflow_status"], "elapsed": 0.0}
    elif ACTIVE:
        from .math_ood import extract_answer, matches

        correct = matches(raw["text"], task["answer"])
        result = {
            "passed": correct,
            "status": "pass"
            if correct
            else ("fail" if extract_answer(raw["text"]) else "format"),
            "elapsed": 0.0,
        }
    else:
        result = sandbox.run_tests(code, task["tests"], timeout=3.0)
    status = result["status"]
    if status == "error":
        raise RuntimeError("isolated evaluator failed on " + task["id"])
    return {
        "task_id": task["id"],
        "passed": result["passed"],
        "status": status,
        "risk": status
        in {"timeout", "resource", "format", "restricted", "workflow_error"},
        "tokens": raw["input_tokens"] + raw["output_tokens"],
        "input_tokens": raw["input_tokens"],
        "output_tokens": raw["output_tokens"],
        "seconds": raw["seconds"],
        "eval_seconds": result["elapsed"],
        "calls": raw.get("calls", 1),
        "truncated": raw["truncated"],
        "answer": raw["text"],
    }


def score_batch(tasks, outputs):
    if any(t["id"] != r["id"] for t, r in zip(tasks, outputs, strict=True)):
        raise ValueError("misaligned outputs")
    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(score_output, tasks, outputs))


def summary(rows):
    n = len(rows)
    if not n or len({r["task_id"] for r in rows}) != n:
        raise ValueError("empty or duplicate tasks")
    counts = Counter(r["status"] for r in rows)
    passed = sum(r["passed"] for r in rows)
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "tokens",
            "input_tokens",
            "output_tokens",
            "seconds",
            "eval_seconds",
            "calls",
        )
    }
    return {
        "n": n,
        "passed": passed,
        "pass_at_1": passed / n,
        "status": dict(counts),
        "avg_tokens": totals["tokens"] / n,
        "avg_seconds": totals["seconds"] / n,
        "totals": totals,
        "timeout_rate": (counts["timeout"] + counts["resource"]) / n,
        "format_rate": (
            counts["format"] + counts["restricted"] + counts["workflow_error"]
        )
        / n,
        "truncation_rate": sum(r["truncated"] for r in rows) / n,
        "risk": sum(r["risk"] for r in rows) / n,
    }


def score_base(seed=17):
    folder = HOME / "runs" / str(seed) / "Base"
    splits = split_mbpp(seed, 10)
    parts = [
        ("fit", splits[0][0]),
        *[(f"cert-{i}", c) for i, (_, c) in enumerate(splits)],
    ]
    if read(folder / "frozen.json") != base.provenance():
        raise ValueError("baseline lock")
    parts.append(("ood", load_humaneval()))
    scores = {}
    for name, tasks in parts:
        raw = folder / f"{name}-raw.json"
        while not raw.exists():
            time.sleep(2)
        d = read(raw)
        if d["key"] != digest([base.provenance(), seed, [t["prompt"] for t in tasks]]):
            raise ValueError(name)
        rows = score_batch(tasks, d["rows"])
        save(folder / f"{name}.json", rows)
        scores[name] = summary(rows)
        print(
            name, len(rows), scores[name]["passed"], scores[name]["status"], flush=True
        )
    save(folder / "metrics.json", scores)
    return scores


if __name__ == "__main__":
    score_base()
