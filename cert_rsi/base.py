"""Fixed zero-shot baseline. OOD outputs are private to the scoring process."""

from .data import load_humaneval, split_mbpp
from .infer import CODE, ENGINE, HOME, SYSTEM, digest, read, request, save


def raw(tasks, seed=17):
    return request([CODE + "\n\n" + t["prompt"] for t in tasks], seed=seed, limit=384)


def provenance():
    return {
        "engine": ENGINE,
        "system": SYSTEM,
        "instruction": CODE,
        "limit": 384,
        "decoding": "greedy",
        "program": "Base",
    }


def generate(seed=17):
    batches = split_mbpp(seed, 10)
    folder = HOME / "runs" / str(seed) / "Base"
    lock = folder / "frozen.json"
    if lock.exists() and read(lock) != provenance():
        raise ValueError("baseline changed")
    if not lock.exists():
        save(lock, provenance())
    for name, tasks in [
        ("fit", batches[0][0]),
        *[(f"cert-{i}", block) for i, (_, block) in enumerate(batches)],
    ] + ([("ood", load_humaneval())] if lock.exists() else []):
        file = folder / f"{name}-raw.json"
        key = digest([provenance(), seed, [t["prompt"] for t in tasks]])
        if not file.exists():
            outputs = raw(tasks, seed)
            save(
                file,
                {
                    "key": key,
                    "rows": [
                        dict(id=t["id"], **o)
                        for t, o in zip(tasks, outputs, strict=True)
                    ],
                },
            )
        if read(file)["key"] != key:
            raise ValueError("prompt drift")
        print("complete", name, len(tasks), flush=True)


if __name__ == "__main__":
    generate()
