"""Fit-only search. Only completed fit evaluations can enter the search archive."""

import ast

from .bench import WORK as HOME
from .bench import fit_only as load_fit
from .infer import digest, read, save
from .measure import BASE, summary

METHODS = ("AFlow", "MIPROv2", "TextGrad", "ADAS", "DGM")
ROUNDS = 10
SLOTS = 5


def best(history):
    return max(history, key=lambda row: row["score"])


def start(seed):
    fit = read(HOME / "runs" / str(seed) / "Base/fit.json")
    return [dict(BASE, score=summary(fit)["pass_at_1"])]


def proposals(method, seed, k, history, fit, tasks):
    feedback = [
        {
            "prompt": t["prompt"],
            "passed": r["passed"],
            "status": r["status"],
            "answer": r["answer"],
        }
        for t, r in zip(tasks, fit, strict=True)
    ]
    assert [r["task_id"] for r in fit] == [t["id"] for t in tasks]
    path = HOME / "runs" / str(seed) / method / f"proposals-{k:02d}.json"
    key = digest([method, seed, k, history, feedback])
    if path.exists():
        if read(path)["key"] != key:
            raise ValueError("proposal inputs changed")
        return read(path)["candidates"]
    s = seed * 1000 + 10 * k
    if method == "AFlow":
        from .aflow import propose

        options = propose(history, feedback, s, SLOTS)
    elif method in ("MIPROv2", "TextGrad"):
        from .prompts import propose

        options = propose(method, history, feedback, s, SLOTS)
    else:
        from .archive import propose
        from .execution import fitted

        options = propose(
            method,
            history,
            feedback,
            s,
            SLOTS,
            fit_check=lambda candidate: summary(fitted(candidate, tasks, seed)),
            parent_feedback=lambda item: fitted(item, tasks, seed),
        )
    assert len(options) == SLOTS
    for i, row in enumerate(options):
        row["round"] = k
        row["slot"] = i
        row.setdefault("valid", bool(row.get("code")))
        row["id"] = (
            digest(ast.dump(ast.parse(row["code"])))[:20]
            if row["valid"]
            else f"invalid-{k}-{i}"
        )
    save(path, {"key": key, "candidates": options})
    print("proposals", method, k, sum(row["valid"] for row in options), flush=True)
    return options


def search(method, seed=17):
    from .execution import fitted

    folder = HOME / "runs" / str(seed) / method
    tasks = load_fit(seed)
    history = start(seed)
    if method == "ADAS":
        from .initial import seeds

        for row in seeds():
            row.update(id=digest(ast.dump(ast.parse(row["code"])))[:20], round=0)
            row["score"] = summary(fitted(row, tasks, seed))["pass_at_1"]
            history.append(row)
        save(folder / "initial.json", history)
    rounds = []
    for k in range(1, ROUNDS + 1):
        incumbent = best(history)
        options = proposals(
            method, seed, k, history, fitted(incumbent, tasks, seed), tasks
        )
        for p in options:
            if not p["valid"]:
                continue
            stats = summary(fitted(p, tasks, seed))
            p["score"] = stats["pass_at_1"]
            history.append(p)
            print(
                method,
                "fit",
                k,
                p["slot"],
                p["id"],
                stats["passed"],
                stats["status"],
                flush=True,
            )
        decision = {
            "round": k,
            "incumbent": incumbent["id"],
            "candidates": options,
            "selected": best(history)["id"],
        }
        save(folder / f"fit-{k:02d}.json", decision)
        rounds.append(decision)
    frozen = {
        "method": method,
        "seed": seed,
        "rounds": rounds,
        "initial": read(folder / "initial.json") if method == "ADAS" else start(seed),
        "fit_tasks": [t["id"] for t in tasks],
        "final": best(history)["id"],
    }
    if (folder / "frozen.json").exists() and read(folder / "frozen.json") != frozen:
        raise RuntimeError("frozen archive differs")
    save(folder / "frozen.json", frozen)
    return frozen


if __name__ == "__main__":
    import sys

    method = sys.argv[1]
    if method not in METHODS:
        raise ValueError(method)
    search(method, int(sys.argv[2]))
