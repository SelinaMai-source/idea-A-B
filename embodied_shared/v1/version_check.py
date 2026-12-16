"""Replay both published LongMemEval aggregation blocks on identical worker metrics."""

import ast
import contextlib
import hashlib
import io
import json
import subprocess

import numpy as np

from .long import REPO, REV, DATA, DIGEST, ROOT, TARGETS, sha, save, exclusion

RELEASE = "6a92d1ab7a7f8815525e43048f752f59e1d711a9"
PINNED = {
    RELEASE: "3ba08df3fe68aa6350b9d6ff0c50131d2eba1e3d675779124ef23f83e3c98df0",
    REV: "efd7fc5969a904717741fadca3c7dc73611ddbb2aaf3ef33117ebb6943b3e346",
}
SCRIPT = "src/retrieval/run_retrieval.py"


def git(*args):
    return subprocess.check_output(["git", "-C", REPO, *args])


def scoring(source, revision):
    if hashlib.sha256(source).hexdigest() != PINNED[revision]:
        raise ValueError("Unexpected upstream source")
    main = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    start = next(
        i
        for i, n in enumerate(main.body)
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "averaged_results"
    )
    end = next(
        i
        for i, n in enumerate(main.body)
        if ast.unparse(n) == "print(json.dumps(averaged_results))"
    )
    block = ast.Module(body=main.body[start:end], type_ignores=[])
    return compile(block, SCRIPT, "exec")


def main():
    if git(
        "diff", "--name-only", RELEASE, REV, "--", "src/retrieval"
    ).decode().splitlines() != [SCRIPT]:
        raise ValueError("Retrieval code drift")
    sources = {rev: git("show", rev + ":" + SCRIPT) for rev in PINNED}
    if len({s.split(b"    averaged_results = {")[0] for s in sources.values()}) != 1:
        raise ValueError("Ranking logic changed")
    if sha(DATA) != DIGEST:
        raise ValueError("Wrong data")
    blocks = {rev: scoring(s, rev) for rev, s in sources.items()}
    root = ROOT / "reproduction"
    by_method = {}
    data = json.loads(DATA.read_bytes())
    for key in TARGETS:
        path = root / f"long_{key}.json"
        if not path.exists():
            continue
        records = json.loads(path.read_bytes())["rows"]
        results = []
        for row, original in zip(records, data, strict=True):
            if row["id"] != original["question_id"] or row["excluded"] != exclusion(
                original
            ):
                raise ValueError("Split mismatch")
            results.append(
                dict(
                    question_id=row["id"],
                    haystack_sessions=original["haystack_sessions"],
                    retrieval_results=dict(
                        metrics=dict(session=row["metrics"], turn={})
                    ),
                )
            )
        by_method[key] = {}
        for rev, block in blocks.items():
            context = dict(results=results, np=np)
            with contextlib.redirect_stdout(io.StringIO()):
                exec(block, context)
            by_method[key][rev] = context["averaged_results"]["session"]
    save(
        root / "long_version_audit.json",
        dict(script_sha256=PINNED, data_sha256=DIGEST, methods=by_method),
    )


if __name__ == "__main__":
    main()
