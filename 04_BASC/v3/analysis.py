"""Validate every cell before seed-level aggregation and inference."""

import hashlib
from itertools import product

import numpy as np
import pandas as pd

from realv2.core import SEEDS, read, write
from realv2.inference import holm, paired
from realv2.panel.cook import LAYOUTS

from .public import BASELINES, BB, COSTS, FULL, GRID, VARIANTS, WB
from .runner import ALL, OUT, fingerprint, paths

ENDPOINTS = ("cumulative", "e5_soups")
HIGH = (0.6, 1.0)
INDEX = ["method", "seed", "layout", "learner", "cost", "seat"]
CORE = [
    "cumulative",
    "e5_soups",
    "e5_reward",
    "participation",
    "reward_drop",
    "share_drop",
    "work_drop",
    "human_work",
    "robot_work",
    "no_work",
]
GAP = OUT / "stage1_gap_diagnosis_v3.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(names, rev=0, phase="dev"):
    rows, logs = [], []
    for name, s, l in product(names, SEEDS, LAYOUTS):
        r = rev if name in VARIANTS else 0
        path = paths(s, l, name, r)[1] / f"{phase}.json"
        q = read(path)
        assert (
            q["method"],
            q["layout"],
            q["seed"],
            q["split"],
            q["rev"],
            q["source"],
        ) == (name, l, s, phase, r, fingerprint(name))
        assert len(q["trace"]) == 24 and q["trace"][-1]["shaping"] == 0
        for t in q["trace"]:
            logs.append(dict(method=name, seed=s, layout=l, revision=r, **t))
        for d, key in zip(q["data"], GRID, strict=True):
            assert (d["learner"], d["cost"], d["seat"]) == key
            assert [e["episode"] for e in d["rows"]] == list(range(1, 6))
            for e in d["rows"]:
                rows.append(
                    dict(
                        method=name,
                        seed=s,
                        layout=l,
                        learner=d["learner"],
                        cost=d["cost"],
                        seat=d["seat"],
                        rng=d["rng"],
                        **e,
                    )
                )
    df = pd.DataFrame(rows)
    validate(df, names)
    return df, pd.DataFrame(logs)


def validate(df, names):
    assert (
        set(df.method) == set(names)
        and set(df.seed) == set(SEEDS)
        and set(df.layout) == set(LAYOUTS)
    )
    assert set(zip(df.learner, df.cost, df.seat)) == set(GRID)
    assert len(df) == len(names) * 3000 and not df.duplicated(INDEX + ["episode"]).any()
    assert set(df.episode) == set(range(1, 6))
    assert df.groupby(["seed", "layout", "learner", "seat"]).rng.nunique().eq(1).all()
    assert (
        np.isfinite(df.select_dtypes("number")).all().all()
        and not df.isna().any().any()
    )
    assert df[["soups", "human_work", "robot_work", "reward"]].ge(0).all().all()


def chains(df):
    x = df.copy()
    x["share"] = x.human_work / (x.human_work + x.robot_work).clip(lower=1)
    c = (
        x.groupby(INDEX)[["reward", "human_work", "robot_work"]]
        .sum()
        .rename(columns={"reward": "cumulative"})
    )
    total = c.human_work + c.robot_work
    c["participation"] = c.human_work / total.clip(lower=1)
    c["no_work"] = (total == 0).astype(float)
    for i in range(1, 6):
        for key in ["reward", "soups", "share", "human_work"]:
            c[f"e{i}_{key}"] = x[x.episode == i].set_index(INDEX)[key]
    for key, col in (("reward", "reward"), ("share", "share"), ("work", "human_work")):
        c[key + "_drop"] = c["e1_" + col] - c["e5_" + col]
    return c.reset_index()


def by_seed(c):
    return (
        c.drop(columns=["layout", "learner", "seat"])
        .groupby(["method", "cost", "seed"])
        .mean()
        .sort_index()
    )


def stats(c, names):
    z = by_seed(c)
    result = {}
    for method in names:
        result[method] = {}
        for cost in COSTS:
            data = z.loc[method, cost].reindex(SEEDS)
            assert len(data) == 5 and np.isfinite(data.values).all()
            result[method][str(cost)] = {
                "mean": data.mean().to_dict(),
                "sd": data.std().to_dict(),
                "seeds": {str(i): row.to_dict() for i, row in data.iterrows()},
            }
    return result


def comparison(data, cost, m, k, ref=FULL):
    def values(name, c):
        return np.array([data[name][str(c)]["seeds"][str(i)][k] for i in SEEDS])

    delta = values(ref, cost) - values(m, cost)
    return dict(metric=k, cost=cost, other=m, deltas=delta.tolist(), **paired(delta))


def correct(tests):
    for t, p in zip(tests, holm([x["p"] for x in tests]), strict=True):
        t["p_holm"] = p
    return tests


def screen(data):
    contrasts = correct(
        [
            comparison(data, c, m, k)
            for c, k, m in product(HIGH, ENDPOINTS, ALL)
            if m != FULL
        ]
    )
    zero = [
        comparison(data, 0.0, m, k) for k, m in product(ENDPOINTS, ALL) if m != FULL
    ]
    failures = [t for t in contrasts if t["difference"] <= 0] + [
        t for t in zero if t["other"] in VARIANTS and t["difference"] < 0
    ]
    return dict(passed=not failures, comparisons=contrasts, zero=zero, failed=failures)


def diagnosis(df):
    c = chains(df)
    data = stats(c, BASELINES)
    evidence = []
    for m, cost in product(BASELINES, COSTS):
        cell = data[m][str(cost)]
        both = cell["mean"]["reward_drop"] > 0 and cell["mean"]["share_drop"] > 0
        for k in ("reward_drop", "share_drop", "work_drop", "cumulative"):
            v = np.array([cell["seeds"][str(i)][k] for i in SEEDS])
            z = np.array([data[m]["0.0"]["seeds"][str(i)][k] for i in SEEDS])
            evidence.append(
                dict(
                    method=m,
                    cost=cost,
                    endpoint=k,
                    joint_decline=bool(both),
                    change_vs_zero=paired(v - z),
                    **paired(v),
                )
            )
    white = correct(
        [comparison(data, c, BB, k, WB) for c, k in product(COSTS, ENDPOINTS)]
    )
    return dict(
        split="dev",
        seeds=SEEDS,
        source=fingerprint(BB),
        episodes=len(df),
        aggregate=data,
        decline_descriptive=evidence,
        oracle_minus_blackbox=white,
        by_learner=c.groupby(["method", "cost", "learner"])[CORE]
        .mean()
        .reset_index()
        .to_dict("records"),
    )


def stage1():
    from .plots import gap

    df, logs = collect(BASELINES)
    raw = OUT / "stage1_episodes_v3.csv"
    df.to_csv(raw, index=False)
    logs.to_csv(OUT / "stage1_training_v3.csv", index=False)
    d = diagnosis(df)
    d["raw_sha256"] = sha(raw)
    write(GAP, d)
    gap(d)
    print("stage1", len(df), sha(GAP))
    print(chains(df).groupby(["method", "cost"])[CORE[:7]].mean().round(4).to_string())


if __name__ == "__main__":
    stage1()
