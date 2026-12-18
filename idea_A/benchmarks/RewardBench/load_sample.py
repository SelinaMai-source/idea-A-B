#!/usr/bin/env python3
"""Load the pinned RewardBench schema sample. Does not score a leaderboard."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sample_bytes():
    expected = "c428ba249b1822078e28a9dba704536436c40d772fd0f625e14293e268f6ec4f"
    cache = Path(os.environ.get("V4", "/root/autodl-tmp/v4")) / "inputs" / expected
    if cache.is_file():
        raw = cache.read_bytes()
    else:
        raw = subprocess.check_output(
            ["git", "show", "4444ceb:idea_A/benchmarks/RewardBench/schema_sample.json"],
            cwd=HERE,
        )
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Sample digest mismatch")
    return raw


def load_sample():
    return json.loads(sample_bytes())


if __name__ == "__main__":
    rows = load_sample()
    print(f"n={len(rows)} fields={sorted(rows[0].keys()) if rows else []}")
    print("This sample is a schema check, not a RewardBench leaderboard score.")
