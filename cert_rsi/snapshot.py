"""Publish a fit-only digest while expensive post-search measurement is pending."""

from collections import Counter

from .bench import RESULTS, WORK
from .infer import digest, read, save
from .search import METHODS, ROUNDS


def snapshot(name, seed=17):
    if name not in METHODS:
        raise ValueError(name)
    archive = read(WORK / "runs" / str(seed) / name / "frozen.json")
    assert (
        len(archive["rounds"]) == ROUNDS
        and seed == archive["seed"]
        and name == archive["method"]
    )
    scores = {p["id"]: p["score"] for p in archive["initial"]}
    table = []
    for row in archive["rounds"]:
        slots = row["candidates"]
        good = [p for p in slots if p["valid"]]
        scores.update({p["id"]: p["score"] for p in good})
        table.append(
            {
                "round": row["round"],
                "selected": row["selected"],
                "fit_passed": round(scores[row["selected"]] * 24),
                "valid": len(good),
                "errors": dict(
                    Counter(p.get("error", "invalid") for p in slots if not p["valid"])
                ),
                "fit_by_program": {p["id"]: round(p["score"] * 24) for p in good},
                "optimizer_tokens": sum(p["optimizer_tokens"] for p in slots),
            }
        )
    target = RESULTS / f"seed{seed}" / name
    item = {
        "seed": seed,
        "method": name,
        "scope": "Frozen fit only, no certification or transfer measurements",
        "archive_sha256": digest(archive),
        "fit_size": 24,
        "rounds": table,
        "valid": sum(r["valid"] for r in table),
        "slots": sum(len(r["candidates"]) for r in archive["rounds"]),
    }
    save(target / "fit_only.json", item)


if __name__ == "__main__":
    import sys

    snapshot(sys.argv[1], int(sys.argv[2]))
