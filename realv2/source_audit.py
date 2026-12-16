"""Recheck pinned artifacts, using only prompt identities from PKU test.

The manifest contains only aggregate counts and whole-file digests. No prompts,
per-user data, generation strings, or test scores are published.
"""

import hashlib
import json
import subprocess
import unicodedata
from collections import Counter, defaultdict

from .core import LAB, ROOT, write

PRISM_REV = "a9ec82149036374768f70e132a2369a750e06bbe"
PKU_REV = "9421ffafec3fa40a1f1a7d567b4d525079477ecb"
QWEN_REV = "a09a35458c702b33eeacc393d103063234e8bc28"
REPOS = LAB.parent / "v1/repos"
PKU = LAB / "data/pku/data"


def prompt_id(prompt):
    text = unicodedata.normalize("NFKC", prompt).casefold()
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def prompts(path):
    with path.open() as f:
        for line in f:
            yield prompt_id(json.loads(line)["prompt"])


def held_out():
    return {key for f in PKU.glob("*/test.jsonl") for key in prompts(f)}


def check_snapshot(name, revision, root):
    data = json.loads((LAB / f"data/{name}.meta").read_text())
    if data["sha"] != revision:
        raise ValueError(f"Version mismatch for {name}")
    summary = {}
    for record in data["siblings"]:
        rel = record["rfilename"]
        if not rel.endswith((".json", ".jsonl", ".txt", ".safetensors")):
            continue
        path = root / rel
        size = path.stat().st_size
        if size != record["size"]:
            raise ValueError(f"Incomplete artifact {path}")
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if "lfs" in record:
            actual, expected = sha, record["lfs"]["sha256"]
        else:
            actual = hashlib.sha1(b"blob %d\x00" % size + path.read_bytes()).hexdigest()
            expected = record["blobId"]
        if actual != expected:
            raise ValueError(f"Bad digest for {path}")
        print("verified", rel, flush=True)
        summary[rel] = {"bytes": size, "sha256": sha}
    return {"revision": revision, "files": summary}


def pku_overlap():
    ids = defaultdict(dict)
    for path in sorted(PKU.glob("*/*.jsonl")):
        ids[path.stem][path.parent.name] = Counter(prompts(path))
    if any(len(ids[k]) != 3 for k in ("train", "test")):
        raise ValueError("Need three verified train and test file pairs")
    train = sum(ids["train"].values(), Counter())
    test = sum(ids["test"].values(), Counter())
    overlap = train.keys() & test.keys()
    return {
        "canonicalization": "NFKC, Unicode casefold, collapse whitespace",
        "train_rows": train.total(),
        "train_unique_prompts": len(train),
        "test_rows": test.total(),
        "test_unique_prompts": len(test),
        "overlapping_prompts": len(overlap),
        "train_rows_excluding_test_prompts": sum(
            n for k, n in train.items() if k not in test
        ),
        "by_train_source_vs_test_source": {
            a: {b: len(x.keys() & y.keys()) for b, y in ids["test"].items()}
            for a, x in ids["train"].items()
        },
    }


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", REPOS / repo, *args], text=True
    ).strip()


def prism():
    repo = "prism-alignment-code"
    if git(repo, "rev-parse", "HEAD") != PRISM_REV:
        raise ValueError("Unexpected PRISM revision")
    blobs = {}
    for name in ("survey", "utterances", "conversations"):
        rel = f"data/{name}.jsonl"
        blob = git(repo, "hash-object", rel)
        if blob != git(repo, "rev-parse", "HEAD:" + rel):
            raise ValueError(f"PRISM file drift: {rel}")
        with (REPOS / repo / rel).open("rb") as f:
            blobs[rel] = {"git_blob": blob, "rows": sum(1 for _ in f)}
    return {"revision": PRISM_REV, "files": blobs}


def main():
    report = {
        "Qwen/Qwen2.5-7B-Instruct": check_snapshot(
            "Qwen2.5-7B-Instruct", QWEN_REV, LAB / "models/qwen"
        ),
        "HannahKirk/prism-alignment": prism(),
        "PKU-Alignment/PKU-SafeRLHF": check_snapshot(
            "PKU-SafeRLHF", PKU_REV, LAB / "data/pku"
        ),
        "pku_raw_split_audit": pku_overlap(),
    }
    print(json.dumps(report["pku_raw_split_audit"], indent=2))
    write(ROOT / "reports/v2/verified_sources.json", report)


if __name__ == "__main__":
    main()
