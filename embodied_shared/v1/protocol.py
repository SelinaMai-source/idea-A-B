"""Paired comparisons, split and budget validation, and immutable test selection."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics as st
from .long import BASE, ROOT, save

SEEDS = (42, 123, 2026, 777, 999)
BUDGETS = ("interactions", "probes", "context", "safety")
PASS = {"REPRODUCED", "CHECKPOINT_VERIFIED"}


def digest(obj):
    data = json.dumps(
        obj, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(data).hexdigest()


def reject_leakage(split_groups):
    if set(split_groups) != {"train", "dev", "test"}:
        raise ValueError("Require train/dev/test")
    seen = set()
    for groups in split_groups.values():
        if not groups or seen.intersection(groups):
            raise ValueError("Empty split or overlapping participant/trajectory groups")
        seen.update(groups)


def paired(records, ours, baselines):
    """Records contain one row per method and seed for a single locked condition."""
    from scipy.stats import t

    if not baselines or len(set(baselines)) != len(baselines) or ours in baselines:
        raise ValueError("Invalid comparison family")
    names = [ours, *baselines]
    lookup = {(r["method"], r["seed"]): r for r in records}
    if len(records) != len(lookup) or set(lookup) != {
        (m, s) for m in names for s in SEEDS
    }:
        raise ValueError("Incomplete, duplicate or unpaired runs")
    for r in records:
        ref = lookup[ours, r["seed"]]
        if (
            not math.isfinite(r["value"])
            or r["sample_hash"] != ref["sample_hash"]
            or not r["sample_hash"]
        ):
            raise ValueError("Nonfinite metric or different paired samples")
        if r["budget"] != ref["budget"] or set(r["budget"]) != set(BUDGETS):
            raise ValueError("Mismatched budgets")
        for k in BUDGETS:
            if not (0 <= r["spent"][k] <= r["budget"][k] < math.inf):
                raise ValueError(f"Invalid {k} usage")
    values = {m: [lookup[m, s]["value"] for s in SEEDS] for m in names}
    results = {m: dict(mean=st.mean(v), std=st.stdev(v)) for m, v in values.items()}
    for m in baselines:
        diff = [a - b for a, b in zip(values[ours], values[m])]
        mu, sd = st.mean(diff), st.stdev(diff)
        err = sd / math.sqrt(len(SEEDS))
        half = float(t.ppf(0.975, 4)) * err
        # No sampling variability: the t statistic is undefined. Do not claim significance.
        p = float(2 * t.sf(abs(mu) / err, 4)) if err else None
        results[m].update(
            paired=diff, delta=mu, delta_std=sd, ci95=[mu - half, mu + half], p=p
        )
    previous = 0.0
    for j, m in enumerate(
        sorted(
            baselines, key=lambda m: 1 if results[m]["p"] is None else results[m]["p"]
        )
    ):
        p = results[m]["p"]
        if p is None:
            results[m]["holm"] = None
        else:
            previous = max(previous, min(1.0, (len(baselines) - j) * p))
            results[m]["holm"] = previous
    return results


def freeze(path, config, split_groups, dev_records, ours, baselines, sign):
    reject_leakage(split_groups)
    if sign not in (-1, 1) or any(r["split"] != "dev" for r in dev_records):
        raise ValueError("Select only on dev")
    scores = paired(dev_records, ours, baselines)
    best = max(sorted(baselines), key=lambda m: sign * scores[m]["mean"])
    lock = dict(
        config=digest(config),
        groups=digest(split_groups),
        baseline=best,
        dev=digest(dev_records),
        family=sorted(baselines),
        ours=ours,
        sign=sign,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(lock, f, sort_keys=True)
    return lock


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    fingerprint: str

    def read(self):
        if not self.path.exists():
            return None
        data = json.loads(self.path.read_text())
        if data["fingerprint"] != self.fingerprint or data["digest"] != digest(
            data["state"]
        ):
            raise ValueError("Changed configuration or corrupted state")
        return data["state"]

    def store(self, cursor, payload, finished=False):
        old = self.read()
        if cursor < 0 or old and (old["finished"] or cursor <= old["cursor"]):
            raise ValueError("Already finished or non-monotone cursor")
        state = dict(cursor=cursor, payload=payload, finished=finished)
        save(
            self.path,
            dict(state=state, digest=digest(state), fingerprint=self.fingerprint),
        )


def execute(args):
    from controlled.protocol import execute as controlled_execute

    return controlled_execute(args)
