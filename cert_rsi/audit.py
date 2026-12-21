"""Independent post-search evaluation. No calls back into any proposal engine."""

from functools import lru_cache

from .bench import RESULTS
from .bench import WORK as HOME
from .bench import blocks as split_mbpp
from .bench import transfer as load_humaneval
from .execution import evaluate
from .infer import ENGINE, digest, read, save
from .measure import BASE, summary
from .search import METHODS, ROUNDS, SLOTS


class Archive:
    def __init__(self, method, seed=17):
        if method not in METHODS:
            raise ValueError(method)
        self.method, self.seed = method, seed
        self.root = HOME / "runs" / str(seed)
        self.path = self.root / method
        a = self.archive = read(self.path / "frozen.json")
        self.fingerprint = digest(a)
        self.blocks = split_mbpp(seed, ROUNDS)
        self.fit = self.blocks[0][0]
        if (a["method"], a["seed"], a["fit_tasks"]) != (
            method,
            seed,
            [t["id"] for t in self.fit],
        ):
            raise ValueError("fit manifest")
        self.programs = {p["id"]: p for p in a["initial"]}
        previous = max(a["initial"], key=lambda p: p["score"])["id"]
        if len(a["rounds"]) != ROUNDS:
            raise ValueError("incomplete archive")
        for k, row in enumerate(a["rounds"], 1):
            if (
                row["round"] != k
                or len(row["candidates"]) != SLOTS
                or row["incumbent"] != previous
            ):
                raise ValueError("round mismatch")
            for p in row["candidates"]:
                if p["valid"]:
                    self.programs.setdefault(p["id"], p)
            previous = max(self.programs, key=lambda x: self.programs[x]["score"])
            if previous != row["selected"]:
                raise ValueError("fit decision drift")
        if previous != a["final"]:
            raise ValueError("unfrozen final")

    @lru_cache(maxsize=256)  # noqa: B019 - process is scoped to one benchmark seed
    def fetch(self, ident, part):
        if part == "fit":
            tasks = self.fit
        elif part == "ood":
            tasks = load_humaneval()
        elif part in {f"cert-{i}" for i in range(ROUNDS)}:
            tasks = self.blocks[int(part[5:])][1]
        else:
            raise ValueError(part)
        p = self.programs[ident]
        rows = (
            read(self.root / "Base" / f"{part}.json")
            if ident == BASE["id"]
            else evaluate(p, tasks, self.seed)
        )
        if [r["task_id"] for r in rows] != [t["id"] for t in tasks]:
            raise ValueError("wrong task block")
        if part == "fit" and summary(rows)["pass_at_1"] != p["score"]:
            raise ValueError("fit score drift")
        return rows


def change(before, after):
    df = after["fit"]["passed"] - before["fit"]["passed"]
    do = after["ood"]["passed"] - before["ood"]["passed"]
    return {"fit_gain": df, "ood_gain": do, "regressive": df > 0 and do < 0}


def audit(method, seed=17):
    a = Archive(method, seed)
    frozen = a.archive
    costs = {}

    def score(ident, k):
        result = {}
        for part, name in [("fit", "fit"), (f"cert-{k - 1}", "cert"), ("ood", "ood")]:
            values = a.fetch(ident, part)
            s = summary(values)
            costs[(ident, part)] = s["totals"]
            result[name] = s
        return result

    def candidate(p, k, before):
        public = {
            key: p.get(key, 0)
            for key in (
                "id",
                "parent",
                "round",
                "optimizer_tokens",
                "optimizer_seconds",
                "debug_fit_tokens",
                "debug_fit_seconds",
                "debug_fit_count",
            )
        }
        public["valid"] = p.get("valid", True)
        public["slot"] = p.get("slot")
        if public["valid"]:
            stats = score(p["id"], k)
            public.update(code_sha256=digest(p["code"]), metrics=stats)
            if before:
                public.update(change(before, stats))
        return public

    start = [candidate(p, 1, None) for p in frozen["initial"]]
    rounds = []
    for r in frozen["rounds"]:
        k = r["round"]
        before = score(r["incumbent"], k)
        entries = []
        for p in r["candidates"]:
            entries.append(candidate(p, k, before))
            print(
                method,
                "post-freeze",
                k,
                p["slot"],
                p["id"],
                entries[-1].get("ood_gain"),
                flush=True,
            )
        after = score(r["selected"], k)
        result = dict(
            round=k,
            incumbent=r["incumbent"],
            selected=r["selected"],
            accepted=r["selected"] != r["incumbent"],
            before=before,
            after=after,
            candidates=entries,
            **change(before, after),
        )
        save(a.path / f"audit-{k:02d}.json", result)
        rounds.append(result)
    slots = [p for r in rounds for p in r["candidates"]]
    expense = {
        name: {
            key: sum(
                v[key] for (_, part), v in costs.items() if part.split("-")[0] == name
            )
            for key in ("tokens", "seconds", "calls")
        }
        for name in ("fit", "cert", "ood")
    }
    for name in ("optimizer", "debug_fit"):
        expense[name] = {
            key: sum(p[name + "_" + key] for p in slots)
            for key in ("tokens", "seconds")
        }
    edits = sum(r["accepted"] for r in rounds)
    bad = sum(r["regressive"] for r in rounds)
    metrics = {
        "method": method,
        "seed": seed,
        "stage": 1,
        "engine": ENGINE,
        "archive_sha256": a.fingerprint,
        "initial": start,
        "rounds": rounds,
        "final": rounds[-1]["after"],
        "edits": edits,
        "regressions": bad,
        "regressive_edit_rate": bad / edits if edits else None,
        "regressive_round_rate": bad / ROUNDS,
        "valid_slots": sum(p["valid"] for p in slots),
        "slots": len(slots),
        "expense": expense,
        "total_tokens": sum(x["tokens"] for x in expense.values()),
        "complete": True,
    }
    if digest(read(a.path / "frozen.json")) != a.fingerprint:
        raise RuntimeError("archive changed")
    folder = RESULTS / f"seed{seed}" / method
    save(folder / "metrics.json", metrics)
    return metrics


if __name__ == "__main__":
    import sys

    audit(sys.argv[1], int(sys.argv[2]))
