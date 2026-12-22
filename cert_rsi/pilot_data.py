"""Prepare the independent MATH pilot on CPU without running any model.

The source and answer normalization are identical to the historical reader.
This study has its own cache, disjoint training panels and transfer protocol.
Only the pilot runner can decide when to score a transfer panel.
"""

import hashlib
import io
import json
import os
import random
import urllib.request
from collections import Counter
from pathlib import Path

from .data import _atomic
from .math_ood import OOD, REVISION, SHARDS, SOURCE, TRAIN, _task

FIT, CERT, ROUNDS = 64, 64, 10
SEEDS = (17, 42, 123, 2026)
PANEL = FIT + CERT * ROUNDS
LEVELS = {"Level 3": 3, "Level 4": 4, "Level 5": 5}
# The pinned solution strings have no scorable final answer under extract_answer.
UNSCORABLE = ("MATH/number_theory/train/661", "MATH/number_theory/train/663")


def _root():
    home = Path(os.environ["CERT_HOME"]).resolve()
    if home.name == "cert_run":
        raise ValueError("Use a separate CERT_HOME for the MATH pilot")
    return home / "data"


def _records(subject, split, *, download=False):
    import pyarrow.parquet as pq

    label, count, size, expected = SHARDS[subject, split]
    name = f"{subject}/{split}-00000-of-00001.parquet"
    path = _root() / "math" / REVISION / name
    cached = path.is_file()
    if cached:
        with path.open("rb") as stream:
            raw = stream.read(size + 1)
    elif download:
        with urllib.request.urlopen(f"{SOURCE}/{name}", timeout=45) as stream:
            raw = stream.read(size + 1)
    else:
        raise FileNotFoundError("Run python -m cert_rsi.pilot_data before the pilot")
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"MATH file size or SHA-256 mismatch for {name}")
    columns = ["problem", "solution", "type", "level"]
    table = pq.ParquetFile(io.BytesIO(raw)).read(columns=columns, use_threads=False)
    if table.num_rows != count or table.column_names != columns:
        raise ValueError(f"Unexpected MATH schema or row count in {name}")
    rows = table.to_pylist()
    if any(r["type"] != label for r in rows):
        raise ValueError(f"Unexpected MATH subject in {name}")
    if not cached:
        _atomic(path, raw)
    return rows


def _key(task):
    return " ".join(task["prompt"].split())


def _train(*, download=False):
    unique, discarded = {}, {}
    for subject in TRAIN:
        for i, row in enumerate(_records(subject, "train", download=download)):
            uid = f"MATH/{subject}/train/{i}"
            if uid in UNSCORABLE:
                discarded[uid] = "unscorable reference"
                continue
            task = _task(subject, "train", i, row)
            key = _key(task)
            if key in unique:
                discarded[uid] = "duplicate of " + unique[key]["id"]
            else:
                unique[key] = task
    return list(unique.values()), discarded


def _partition(tasks):
    # A seed gets 704 new questions even when a caller requests a shorter prefix.
    if len(tasks) < PANEL * len(SEEDS):
        raise ValueError("Insufficient disjoint training questions for four seeds")
    pool = tasks.copy()
    panels = {}
    for seed in SEEDS:
        random.Random(seed).shuffle(pool)
        panels[seed], pool = pool[:PANEL], pool[PANEL:]
    return panels


def _test(*, download=False):
    tasks = []
    for subject in OOD:
        rows = _records(subject, "test", download=download)
        selected = [
            dict(_task(subject, "test", i, row), subject=subject, level=LEVELS[row["level"]])
            for i, row in enumerate(rows)
            if row["level"] in LEVELS
        ]
        if not selected:
            raise ValueError(f"Missing transfer subject {subject}")
        tasks.extend(selected)
    if len(set(map(_key, tasks))) != len(tasks):
        raise ValueError("Duplicate OOD question")
    return tasks


def _digest(tasks):
    ids = [t["id"] for t in tasks]
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _panel_info(panel):
    return {
        "fit": FIT,
        "fit_sha256": _digest(panel[:FIT]),
        "cert": len(panel) - FIT,
        "cert_sha256": _digest(panel[FIT:]),
        "cert_block_sha256": [
            _digest(panel[i : i + CERT]) for i in range(FIT, len(panel), CERT)
        ],
    }


def _manifest_path():
    return _root() / "pilot_manifest.json"


def prepare():
    """Verify all five immutable inputs and freeze only counts, IDs and digests."""
    train, discarded = _train(download=True)
    ood = _test(download=True)
    if set(map(_key, train)).intersection(map(_key, ood)):
        raise ValueError("Train and transfer questions overlap")
    panels = _partition(train)
    manifest = {
        "version": 1,
        "source": SOURCE,
        "shards": {
            f"{s}/{part}": {"rows": n, "bytes": size, "sha256": sha}
            for (s, part), (_, n, size, sha) in SHARDS.items()
        },
        "deduplication": "collapse whitespace and retain first occurrence",
        "train": len(train),
        "discarded_train": discarded,
        "unused_train": len(train) - PANEL * len(SEEDS),
        "seed_order": list(SEEDS),
        "panels": {str(s): _panel_info(p) for s, p in panels.items()},
        "transfer": len(ood),
        "transfer_sha256": _digest(ood),
        "transfer_by_subject_level": dict(Counter(
            f"{t['subject']}/{t['level']}" for t in ood
        )),
        "excluded_test_levels": sum(SHARDS[s, "test"][1] for s in OOD) - len(ood),
    }
    path = _manifest_path()
    raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("MATH pilot manifest drift")
    else:
        _atomic(path, raw)
    return manifest


def blocks(seed, rounds=ROUNDS):
    """Fixed fit panel and ordered one-use certification blocks. Train only."""
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("Unregistered MATH pilot seed")
    if type(rounds) is not int or not 1 <= rounds <= ROUNDS:
        raise ValueError("Expected one to ten blocks")
    manifest = json.loads(_manifest_path().read_text())
    panel = _partition(_train()[0])[seed]
    if manifest["panels"][str(seed)] != _panel_info(panel):
        raise ValueError("Training panel order changed")
    return [
        ([r.copy() for r in panel[:FIT]], panel[i : i + CERT])
        for i in range(FIT, FIT + rounds * CERT, CERT)
    ]


def transfer():
    """Return the full level 3–5 pool for the runner's frozen stratified split."""
    manifest = json.loads(_manifest_path().read_text())
    tasks = _test()
    if manifest["transfer_sha256"] != _digest(tasks):
        raise ValueError("Transfer panel order changed")
    return tasks


if __name__ == "__main__":
    summary = prepare()
    print("MATH pilot data ready", summary["train"], "train", summary["transfer"], "OOD")
