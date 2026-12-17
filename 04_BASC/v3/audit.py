"""Additional checks independent of the pandas groupby implementation."""

import csv
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .public import BASELINES, FULL, VARIANTS


def integer_gate(path, d):
    # The experiment has equal cell counts, so use exact totals for the
    # strict comparisons. This catches even a floating-point tie.
    counts = Counter()
    scores = Counter()
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (row["method"], float(row["cost"]))
            counts[key] += 1
            scores[key, "cumulative"] += Decimal(row["reward"])
            if row["episode"] == "5":
                scores[key, "e5_soups"] += int(row["soups"])
    assert len(counts) == 40 and set(counts.values()) == {750}
    missed = set()
    for c in (0.6, 1.0, 0.0):
        for m in (*BASELINES, *VARIANTS[1:]) if c else VARIANTS[1:]:
            for k in ("cumulative", "e5_soups"):
                delta = scores[(FULL, c), k] - scores[(m, c), k]
                if delta < 0 or (c and not delta):
                    missed.add((c, m, k))
    logged = {(t["cost"], t["other"], t["metric"]) for t in d["screen"]["failed"]}
    assert missed == logged and d["screen"]["passed"] == (not missed)
    return len(missed)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest():
    root = Path(__file__).resolve().parents[1]
    out = root / "results"
    counts = {}
    for p in sorted(out.glob("*_decision_v3.json")):
        d = json.loads(p.read_text())
        raw = p.with_name(p.name.replace("decision", "episodes")).with_suffix(".csv")
        counts[p.name] = integer_gate(raw, d)
    paths = [p for p in out.glob("*_v3.*") if p.name != "audit_v3.json"]
    paths.extend(p for p in (root / "v3").iterdir() if p.is_file())
    paths.extend([root / "REPORT.md", root / "REPORT_v3.md"])
    return dict(
        failed_exact_checks=counts,
        sha256={str(p.relative_to(root)): digest(p) for p in sorted(paths)},
    )
