"""Optional attribute comparison. Prompt identifiers never stand for human rater counts."""

from collections import defaultdict
import gzip
import json
import subprocess
from realv2.core import digest, read
from realv2.source_audit import prompt_id
from .env_data import VALUE_ROOT, LEGACY, sha, pair_ok, tokenizer

REV = "990b2711a36180dd19d9c94b8627844866f8982a"
ATTRS = ("helpfulness", "correctness", "coherence", "complexity")
FILES = {
    "train": "c0d7e91d738d42e8a08070db26c4c09a9c7631308e1f0fd380ff43d130c9f713",
    "validation": "610eeb5289494d613c4c0f70aade2df8df0b499f3a24e76d232f74e6909d010a",
}


def groups(split):
    path = VALUE_ROOT / "download" / f"{split}.jsonl.gz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial")
        subprocess.run(
            [
                "curl",
                "--fail",
                "--retry",
                "4",
                "--max-time",
                "180",
                "-LsS",
                f"https://huggingface.co/datasets/nvidia/HelpSteer2/resolve/{REV}/{path.name}",
                "-o",
                tmp,
            ],
            check=True,
        )
        if sha(tmp) != FILES[split]:
            raise ValueError("Download mismatch")
        tmp.replace(path)
    if sha(path) != FILES[split]:
        raise ValueError("HelpSteer2 checksum")
    rows = defaultdict(list)
    with gzip.open(path, "rt") as f:
        for s in f:
            r = json.loads(s)
            rows[prompt_id(r["prompt"])].append(r)
    return rows


def build_attributes():
    # Use this alternative only in response to a failed, adequately powered PRISM group.
    from .guards import fallback_allowed

    if not fallback_allowed(read(VALUE_ROOT / "prism" / "screen.json")["judge"]):
        raise RuntimeError("Fallback is locked")
    excluded = {
        r["id"]
        for file in LEGACY.glob("*.json")
        if file.stem != "audit"
        for r in read(file)
    }
    train, official = groups("train"), groups("validation")
    ordered = sorted(
        set(train) - excluded - set(official), key=lambda k: digest("attribute:" + k)
    )
    # The official validation set has fewer than 150 non-tied complexity comparisons.
    # Add a fixed reserved block from train BEFORE any scoring, report both panels.
    reserve = set(ordered[:400])
    judge_fit = set(ordered[400:2400])
    tables = defaultdict(list)
    tok = tokenizer("q7")
    for pid in ordered + sorted(set(official) - excluded):
        hold = pid in reserve or pid in official
        rows = official[pid] if pid in official else train[pid]
        if (
            len(rows) != 2
            or rows[0]["prompt"] != rows[1]["prompt"]
            or not rows[0]["prompt"].strip()
        ):
            continue
        if (
            not all(r["response"].strip() for r in rows)
            or rows[0]["response"].strip() == rows[1]["response"].strip()
        ):
            continue
        for g, attr in enumerate(ATTRS):
            lo, hi = sorted(rows, key=lambda r: r[attr])
            if hi[attr] == lo[attr]:
                continue
            # Internal 'user' is the clustering key consumed by the shared fitter. No annotator ID exists.
            row = dict(
                id=pid,
                user=pid,
                group=g,
                prompt=hi["prompt"],
                history=[],
                type=attr,
                chosen=hi["response"],
                rejected=lo["response"],
                high=hi[attr] / 4,
                low=lo[attr] / 4,
            )
            if hold or pid in judge_fit:
                tables["prism_judge"].append(
                    dict(row, validation=hold, official=pid in official)
                )
            elif pair_ok(tok, row):
                tables["prism_train"].append(row)
    # Retain the PRISM requests and their real user IDs for policy evaluation only.
    for part in ("dev", "test"):
        key = "prism_" + part
        tables[key] = read(VALUE_ROOT / "prism" / (key + ".json"))
    if set(r["group"] for r in tables["prism_train"]) != set(range(4)):
        raise ValueError("Missing training axis")
    return tables, dict(
        source="helpsteer",
        dataset="nvidia/HelpSteer2",
        revision=REV,
        sha256=FILES,
        features=ATTRS,
        validation="official validation plus first 400 train prompt hashes",
        supplement=400,
        unit="prompt",
        interpretation="Higher complexity is an attribute orientation, not evidence of desirability. No user identifiers are released.",
    )


def cache_attributes():
    """Encode a response once even when it supports multiple attribute labels."""
    import torch
    from .preference import folder, Encoder, data
    from .env_data import load, save

    root = folder() / "q7"
    if (root / "vectors.pt").exists():
        return
    idx = {}
    gather = []
    entries = []
    for r in data():
        for field in ("chosen", "rejected"):
            k = (r["id"], r[field])
            if k not in idx:
                idx[k] = len(entries)
                entries.append((r, r[field]))
            gather.append(idx[k])
    enc = Encoder("q7")
    items = [enc.ids(r, a) for r, a in entries]
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    chunks = []
    for start in range(0, len(order), 128):
        dest = root / f"unique-{start}.pt"
        ids = order[start : start + 128]
        if not dest.exists():
            vec = torch.cat(
                [
                    enc.encode([items[i] for i in ids[j : j + 8]])
                    for j in range(0, len(ids), 8)
                ]
            )
            save(dest, vec)
        chunks.append(load(dest))
        print("HelpSteer2", start + len(ids), len(order), flush=True)
    matrix = torch.cat(chunks)[torch.argsort(torch.tensor(order))][gather].reshape(
        -1, 2, chunks[0].shape[-1]
    )
    if not torch.isfinite(matrix).all():
        raise ValueError("Invalid attribute features")
    save(root / "vectors.pt", matrix)
