"""Audit the dev-only selection, then freeze the exact models for fresh draws."""

import sys
from itertools import product

import pandas as pd

from realv2.core import SEEDS, read, write
from realv2.panel.cook import LAYOUTS

from .analysis import (
    ALL,
    CORE,
    GAP,
    OUT,
    chains,
    collect,
    diagnosis,
    screen,
    sha,
    stats,
    validate,
)
from .method import SETTINGS
from .public import BASELINES, BB, FULL, VARIANTS
from .runner import HERE, fingerprint, paths

LOCK = OUT / "freeze_v3.json"


def require_stage1():
    raw = OUT / "stage1_episodes_v3.csv"
    d = read(GAP)
    assert d["raw_sha256"] == sha(raw) and d["source"] == fingerprint(BB)
    frame = pd.read_csv(raw)
    validate(frame, BASELINES)
    assert d["aggregate"] == diagnosis(frame)["aggregate"]
    assert (OUT / "plot_gap_diagnosis_v3.png").is_file()
    return frame


def weights(s, l, n, r):
    path = paths(s, l, n, r)[0]
    return f"{s}/{l}/{n}", sha(path)


def verify_weight(s, l, n, r):
    frozen = read(LOCK)
    assert r == (frozen["revision"] if n in VARIANTS else 0)
    k, h = weights(s, l, n, r)
    assert frozen["sha256"][k] == h


def locations(revision, phase):
    prefix = f"{phase}_r{revision}"
    return tuple(
        OUT / f"{prefix}_{kind}_v3.{ext}"
        for kind, ext in (
            ("episodes", "csv"),
            ("training", "csv"),
            ("decision", "json"),
        )
    )


def decide(frame, r, phase):
    validate(frame, ALL)
    c = chains(frame)
    data = stats(c, ALL)
    return dict(
        revision=r,
        split=phase,
        configuration=SETTINGS[r],
        seeds=list(SEEDS),
        episodes=len(frame),
        aggregate=data,
        screen=screen(data),
        sources=dict(baselines=fingerprint(BB), variants=fingerprint(FULL)),
    )


def evidence(r):
    raw, _, decision = locations(r, "dev")
    data = read(decision)
    assert data["raw_sha256"] == sha(raw)
    d = decide(pd.read_csv(raw), r, "dev")
    assert all(data[k] == v for k, v in d.items())
    return data


def manifest(r):
    require_stage1()
    results = [evidence(i) for i in range(r + 1)]
    if [d["screen"]["passed"] for d in results] != [False] * r + [True]:
        raise RuntimeError("No first passing dev round at the requested revision")
    return dict(
        revision=r,
        source=results[-1]["sources"],
        config=SETTINGS[r],
        protocol=sha(HERE / "PROTOCOL.md"),
        stage1=sha(GAP),
        decisions=[sha(locations(i, "dev")[2]) for i in range(r + 1)],
        sha256=dict(
            weights(s, l, n, r if n in VARIANTS else 0)
            for s, l, n in product(SEEDS, LAYOUTS, ALL)
        ),
    )


def authorize(r):
    if not LOCK.exists() or read(LOCK) != manifest(r):
        raise RuntimeError(
            "Locked split requires matching frozen dev evidence and checkpoints"
        )


def analyze(r, phase):
    if phase == "dev":
        if LOCK.exists() or any(evidence(i)["screen"]["passed"] for i in range(r)):
            raise RuntimeError("Dev selection is closed")
        df, logs = collect(VARIANTS, r)
        frame = pd.concat([require_stage1(), df], ignore_index=True)
    elif phase == "test":
        authorize(r)
        frame, logs = collect(ALL, r, phase)
        assert set(frame.rng).isdisjoint(set(require_stage1().rng))
    else:
        raise ValueError(phase)
    d = decide(frame, r, phase)
    raw, trace, decision = locations(r, phase)
    frame.to_csv(raw, index=False)
    logs.to_csv(trace, index=False)
    d["raw_sha256"] = sha(raw)
    write(decision, d)
    if phase == "dev" and d["screen"]["passed"]:
        write(LOCK, manifest(r))
        authorize(r)
    print(
        "split", phase, "revision", r, "failed inequalities", len(d["screen"]["failed"])
    )
    print(
        chains(frame).groupby(["method", "cost"])[CORE[:5]].mean().round(5).to_string()
    )
    print(logs.groupby("method").mean(numeric_only=True).round(5).to_string())


if __name__ == "__main__":
    analyze(int(sys.argv[2]), sys.argv[1])
