#!/usr/bin/env python3
"""Load the pinned MultiPref subset. Does not invent a single ground-truth label."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sample_bytes():
    expected = "8eba3a14d0d6a03c4257c09ad618345bc758682642a1b5e74e5760e010f1ba9c"
    cache = Path(os.environ.get("V4", "/root/autodl-tmp/v4")) / "inputs" / expected
    if cache.is_file():
        raw = cache.read_bytes()
    else:
        raw = subprocess.check_output(
            ["git", "show", "4444ceb:idea_A/benchmarks/MultiPref/subset.json"], cwd=HERE
        )
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Sample digest mismatch")
    return raw


def load_subset(split=None):
    rows = json.loads(sample_bytes())
    if split is None:
        return rows
    return [row for row in rows if row.get("split") == split]


def load_ids():
    return json.loads((HERE / "subset_ids.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    data = load_subset()
    print(
        f"n={len(data)} splits={{k: sum(1 for r in data if r['split']==k) for k in ('train','val','test')}}"
    )
    print(
        "annotation types preserved: normal_worker_annotations, expert_worker_annotations, model_generated_gpt4"
    )
