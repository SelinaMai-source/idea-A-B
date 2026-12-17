"""Recompute decisions from published CSVs, then render or check all reported values."""

import json
import sys

import pandas as pd
from PIL import Image

from realv2.core import SEEDS, read, write

from . import plots
from .audit import manifest
from .analysis import ALL, CORE, ENDPOINTS, GAP, HIGH, OUT, chains, diagnosis, sha
from .gate import HERE, LOCK, decide, evidence, locations, require_stage1
from .public import BASELINES, COSTS, FULL, NOH, NOI, VARIANTS


def table(labels, rows):
    def render(row):
        assert len(row) == len(labels)
        return "| " + " | ".join(map(str, row)) + " |"

    return "\n".join(
        [render(labels), render(["---"] * len(labels)), *map(render, rows)]
    )


def means(d, m, c):
    return d["aggregate"][m][str(c)]["mean"]


def summary(d, names, costs):
    rows = []
    for c in costs:
        for m in names:
            a = means(d, m, c)
            rows.append(
                [
                    m,
                    f"{c:.1f}",
                    f"{a['cumulative']:.3f}",
                    f"{a['e5_soups']:.4f}",
                    f"{a['e5_reward']:.3f}",
                    f"{a['participation'] * 100:.2f}",
                    f"{a['reward_drop']:+.3f}",
                    f"{a['share_drop'] * 100:+.2f}",
                    f"{a['work_drop']:+.3f}",
                ]
            )
    return table(
        [
            "Leader",
            "c",
            "5-game points",
            "E5 soups",
            "E5 points",
            "Share %",
            "Δ points",
            "Δ pp",
            "Δ work",
        ],
        rows,
    )


def ci(t):
    return "[" + ", ".join(f"{v:.4f}" for v in t["ci95"]) + "]"


def contrasts(ts):
    return table(
        ["Cost", "Endpoint", "Comparator", "Δ", "95% CI", "p", "Holm p", "Exact p"],
        [
            [
                t["cost"],
                t["metric"],
                t["other"],
                f"{t['difference']:+.4f}",
                ci(t),
                f"{t['p']:.5g}",
                f"{t['p_holm']:.5g}",
                f"{t['exact_sign_flip']:.5g}",
            ]
            for t in ts
        ],
    )


def stage_one(d):
    obs = [
        t
        for t in d["decline_descriptive"]
        if t["endpoint"] == "reward_drop" and t["cost"] in HIGH
    ]
    joint = sum(t["joint_decline"] for t in obs)
    n = sum(t["ci95"][0] > 0 for t in obs)
    excess = sum(t["change_vs_zero"]["ci95"][0] > 0 for t in obs)
    whites = [
        t
        for t in d["oracle_minus_blackbox"]
        if t["metric"] == "cumulative" and t["cost"] in HIGH
    ]
    lines = [
        "## Stage 1 · Does high private effort cost explain a late-game decline?",
        f"The 18,000-game development panel includes {joint}/12 high-cost method–cost cells with lower mean score **and** lower mean participation in E5 than E1. In {n}/12 cells the unadjusted paired 95% t interval for point loss lies above zero. In {excess}/12 the interval for excess point loss relative to the zero-cost condition lies above zero. These descriptive tests share seeds and are exploratory.",
        "For example, the mean FCP score losses at costs 0, 0.6 and 1.0 are "
        + ", ".join(f"{means(d, 'FCP', c)['reward_drop']:.3f}" for c in [0.0, *HIGH])
        + " points. A temporal decline also occurs in the common-interest condition. This weakens a general claim of cost-induced collapse.",
        "The oracle-minus-surrogate contrasts in five-game points are "
        + " and ".join(
            f"{t['difference']:+.3f} at c = {t['cost']} (Holm p = {t['p_holm']:.4g})"
            for t in whites
        )
        + ". The observed order reverses between these costs. The eight oracle comparisons form a separate exploratory family. Neither a universal oracle advantage nor a general loss of cooperation from hidden costs follows.",
        "![Baseline diagnosis](results/plot_gap_diagnosis_v3.png)",
        "For the descriptive tables, Δ means E1 minus E5. Positive values denote a decline. Participation pools work over the five games within a chain, with zero for a zero denominator. Δ pp is the change in episode-specific work share in percentage points. Δ work is the change in the human event count. The official point value of a delivery can vary, so delivery counts are measured directly.",
        summary(d, BASELINES, COSTS),
        "### Paired evidence for score decline",
        table(
            ["Leader", "c", "E1 − E5", "95% CI", "Loss minus zero-cost loss", "95% CI"],
            [
                [
                    t["method"],
                    t["cost"],
                    f"{t['difference']:.3f}",
                    ci(t),
                    f"{t['change_vs_zero']['difference']:+.3f}",
                    ci(t["change_vs_zero"]),
                ]
                for t in obs
            ],
        ),
        "The [diagnosis](results/stage1_gap_diagnosis_v3.json) also gives per-seed estimates, changes in raw work, oracle tests and stratification by partner algorithm.",
    ]
    return "\n\n".join(lines)


def failures(d):
    counts = d["screen"]["failed"]
    return [sum(t["cost"] == c for t in counts) for c in [*HIGH, 0.0]]


def rounds_table(rounds):
    rows = []
    for d in rounds:
        cfg = d["configuration"]
        items = [d["revision"], cfg["gain"], 40 * cfg["windows"]]
        for c in HIGH:
            a = means(d, FULL, c)
            items.append(f"{a['cumulative']:.3f} / {a['e5_soups']:.4f}")
        items.extend(failures(d))
        rows.append(items)
    return table(
        [
            "Round",
            "Context gain",
            "IC steps",
            "0.6 points / E5",
            "1.0 points / E5",
            "Misses 0.6 /18",
            "Misses 1.0 /18",
            "Misses 0 /6",
        ],
        rows,
    )


def log_text(rounds, opened):
    lines = [
        "# BASC-v3 development log",
        "The original protocol is in commit 369785f. A failed engineering launch found that static COLE snapshots received a 121-dimensional actor instead of the 105-dimensional board network. Projecting out the always-zero context reproduced its logits. The slack learner was also differentiated from PG using advantage-weighted imitation before the complete restart. No outcome from the failed run was used. Commit 4386fb0 fixes the three candidate configurations before stage 1 completed. Each development round uses all five seeds and the identical six-baseline panel. The high-cost requirement is strict. Zero-cost ties with ablations are allowed.",
        rounds_table(rounds),
    ]
    for i, d in enumerate(rounds):
        _, trace, _ = locations(i, "dev")
        logs = pd.read_csv(trace)
        actual = logs[logs.method == FULL]
        assert len(actual) == 600
        note = [
            "Start with unit gain and an 80-step behavioral yield window.",
            "Test whether a stronger recurrent input helps the warm-start actor use history. Raise the context gain from one to four, leaving the Markov control unchanged.",
            "Test whether short, sparse exposure windows mismeasure contribution. Extend IC accounting from 80 to 200 steps, keeping the 40-step filter and the total penalty weight fixed. The IC-free control is unchanged.",
        ][i]
        lines.extend(
            [
                f"## Round {i}",
                note,
                f"The full model averages a context norm of {actual.context_norm.mean():.5f}, a public threshold prediction of {actual.threshold.mean():.5f} and an IC debit of {actual.ic_penalty.mean():.5f} per training chain. The gate recorded {len(d['screen']['failed'])} failed inequalities. See [all comparisons]({locations(i, 'dev')[2].name}).",
            ]
        )
    lines.append(
        "The first passing revision was frozen before test evaluation."
        if opened
        else "No development round passed. The locked split remains unopened. The report uses the final predeclared round, including all of its failures."
    )
    return "\n\n".join(lines) + "\n"


def audit_data(rounds):
    findings = []
    for info in rounds:
        i = info["revision"]
        path = OUT / f"dev_r{i}_probe_v3.csv"
        df = pd.read_csv(path)
        keys = ["seed", "layout", "learner", "cost", "seat"]
        panel = pd.read_csv(locations(i, "dev")[0])
        ref = panel[(panel.method == FULL) & (panel.episode == 1)][keys]
        assert len(df) == 600 and set(df.revision) == {i}
        assert len(df.merge(ref, on=keys, validate="one_to_one")) == 600
        assert (
            df[["estimate", "tv", "changed"]]
            .apply(lambda x: x.between(0.0, 1.0).all())
            .all()
        )
        findings.append(
            dict(
                round=i,
                n=len(df),
                input_sha256=sha(path),
                estimate_by_cost={
                    str(k): v for k, v in df.groupby("cost").estimate.mean().items()
                },
                mae=(df.estimate - df.cost).abs().mean().item(),
                constant_mae=(df.cost - 0.5).abs().mean().item(),
                tv=df.tv.mean().item(),
                changed=df.changed.mean().item(),
            )
        )
    return findings


def audit_text(probes):
    rows = []
    for d in probes:
        rows.append(
            [
                d["round"],
                *[f"{d['estimate_by_cost'][str(c)]:.4f}" for c in COSTS],
                f"{d['mae']:.4f}",
                f"{d['tv']:.5f}",
                f"{100 * d['changed']:.3f}",
            ]
        )
    final = probes[-1]
    spread = final["estimate_by_cost"]["1.0"] - final["estimate_by_cost"]["0.0"]
    return "\n\n".join(
        [
            "### Does the history channel distinguish private costs?",
            "This post hoc dev diagnostic replays the 600 original full-policy chains per round, using the same action uniforms. Every recorded game must match before an estimate is logged. The simulator uses cost during adaptation. The analyst joins those labels to predictions only after inference. For each chain we average the 50 threshold estimates. We also compare action distributions at the same visited states with the recurrent input present and zeroed. TV is mean total variation. The last column measures how often the most likely action changes.",
            table(
                [
                    "Round",
                    "Estimate c=0",
                    "c=0.3",
                    "c=0.6",
                    "c=1.0",
                    "MAE",
                    "TV",
                    "Changed %",
                ],
                rows,
            ),
            f"The final estimate changes by {spread:+.4f} between the extreme cost conditions. A constant 0.5 estimate has mean absolute error {final['constant_mae']:.4f}. The filter is trained against a public proxy, so this check measures its usefulness for recovering cost. Masking context measures local action sensitivity. It cannot identify how a different policy would have changed the partner learning trajectory. Replays add no independent observations.",
        ]
    )


def adjustments(rounds, probes):
    def full(r, c):
        return means(rounds[r], FULL, c)["cumulative"]

    sentences = []
    if len(rounds) > 1:
        change = ", ".join(f"{full(1, c) - full(0, c):+.2f} at c = {c}" for c in HIGH)
        sentences.append(
            f"Amplifying the context shifted five-game points by {change}. Local action sensitivity changed from {probes[0]['tv']:.4f} to {probes[1]['tv']:.4f} in mean TV. The Markov control reproduced all 3,000 scores and work counts exactly across these rounds."
        )
    if len(rounds) > 2:
        change = ", ".join(f"{full(2, c) - full(1, c):+.2f} at c = {c}" for c in HIGH)
        sentences.append(
            f"Lengthening the IC accounting interval at fixed gain shifted points by {change}. The IC-free control reproduced all 3,000 records across rounds 1 and 2. The last contrast isolates timing under high gain. It does not test a longer interval at unit gain."
        )
    if any(x["mae"] >= x["constant_mae"] for x in probes):
        mistakes = sum(x["mae"] >= x["constant_mae"] for x in probes)
        sentences.append(
            f"In {mistakes} of {len(probes)} rounds the public estimator failed to improve on a constant 0.5 cost estimate by mean absolute error. Sensitivity to past interactions provides limited evidence about recovery of the private cost."
        )
    return " ".join(sentences)


def report(d, rounds, gap, opened, probes):
    split = d["split"].upper()
    comparisons = d["screen"]["comparisons"]
    nwin = sum(t["difference"] > 0 for t in comparisons)
    significant = sum(t["p_holm"] < 0.05 and t["difference"] > 0 for t in comparisons)
    reverse = [
        t for t in comparisons if t["difference"] <= 0 and t["other"] in VARIANTS
    ]
    decision = (
        "Development passed. The table below evaluates the frozen first passing configuration on additional paired test streams."
        if opened
        else "**Development gate failed. Locked test remains closed.** All method comparisons and figures below are development results. No held-out score is available."
    )
    leader_rows = []
    for c in HIGH:
        for k in ENDPOINTS:
            best = max(BASELINES, key=lambda m: means(d, m, c)[k])
            ab = max(VARIANTS[1:], key=lambda m: means(d, m, c)[k])
            val = means(d, FULL, c)[k]
            leader_rows.append(
                [
                    c,
                    k,
                    f"{val:.4f}",
                    best,
                    f"{val - means(d, best, c)[k]:+.4f}",
                    ab,
                    f"{val - means(d, ab, c)[k]:+.4f}",
                ]
            )
    parts = [
        "# BASC-v3 · Incentives in five-game Overcooked partnerships",
        decision,
        f"Round {d['revision']} won {nwin} of 36 strict high-cost comparisons by sample mean on {split}. Of these, {significant} survive two-sided Holm correction at 0.05. The full policy tied or trailed an ablation on {len(reverse)} of 12 high-cost ablation comparisons. Selecting the best comparator separately for each row is descriptive.",
        table(
            [
                "c",
                "Endpoint",
                "BASC-v3",
                "Best baseline",
                "Full − best",
                "Best ablation",
                "Full − best ablation",
            ],
            leader_rows,
        ),
        "The research question is whether a history-conditioned leader can preserve sparse team performance when effort is privately costly, using only public partner behavior. We examine whether baselines degrade as partners adapt, how access to the partner model changes scores, and whether filtering, history and incentive regularization add independent gains.",
        stage_one(gap),
        "## Stage 2 · Development and selection",
        "There are 18 inequalities at each high cost, plus six zero-cost non-degradation checks against the ablations. Each high-cost endpoint must increase strictly for every comparison. Decisions use unrounded five-seed means. The same baseline panel is reused throughout. See the [optimization log](results/optimization_log_v3.md).",
        rounds_table(rounds),
        adjustments(rounds, probes),
        f"### {split} comparison",
        "![High-cost comparison](results/plot_main_v3.png)",
        summary(d, ALL, HIGH),
        "![Trajectories](results/plot_long_horizon_v3.png)",
        "![Ablations](results/plot_ablation_v3.png)",
        audit_text(probes),
        "### Common-interest and intermediate-cost checks",
        summary(d, ALL, [0.0, 0.3]),
        f"### Seed-level results · {split}",
        "Each entry gives five-game points and E5 deliveries, averaged over 30 deployments per seed and cost. Each seed covers five layouts, three partner learners and two seats.",
        table(
            ["c", "Method", *SEEDS],
            [
                [
                    c,
                    m,
                    *[
                        f"{v['cumulative']:.3f} / {v['e5_soups']:.4f}"
                        for v in d["aggregate"][m][str(c)]["seeds"].values()
                    ],
                ]
                for c in HIGH
                for m in ALL
            ],
        ),
        f"### Paired differences · {split}",
        "Δ is BASC-v3 minus comparator. Intervals are unadjusted two-sided paired t intervals with four degrees of freedom. Holm adjustment covers all 36 high-cost comparisons jointly. The exact two-sided sign-flip sensitivity test has a minimum attainable p of 0.0625 with five nonzero independent pairs. Degenerate comparisons receive a conservative t-test p of one. Development inference is exploratory because the same seeds informed selection.",
        contrasts(comparisons),
        (HERE / "interpretation.md").read_text().strip(),
        "## Audit trail",
        "The [metrics](results/metrics_v3.json), [ablations](results/ablations_v3.json) and [stratified results](results/stress_test_v3.json) contain the underlying estimates. A full CSV and decision file accompany each round. The report generator checks exact CSV cell coverage, regenerates the statistics and validates both report copies. Model checkpoints stay in local experiment storage.",
    ]
    return "\n\n".join(parts) + "\n"


def bundles():
    frame = require_stage1()
    gap = diagnosis(frame)
    gap["raw_sha256"] = sha(OUT / "stage1_episodes_v3.csv")
    assert json.loads(json.dumps(gap)) == read(GAP)
    rounds = []
    prev = None
    for i in range(3):
        if not locations(i, "dev")[2].exists():
            break
        d = evidence(i)
        f = pd.read_csv(locations(i, "dev")[0])
        pd.testing.assert_frame_equal(
            f[f.method.isin(BASELINES)].reset_index(drop=True), frame
        )
        if i:
            same = NOH if i == 1 else NOI
            pd.testing.assert_frame_equal(
                f[f.method == same], prev[prev.method == same]
            )
        prev = f
        rounds.append(d)
    assert rounds and not any(x["screen"]["passed"] for x in rounds[:-1])
    d = rounds[-1]
    revision = d["revision"]
    opened = d["screen"]["passed"]
    if opened:
        assert read(LOCK)["revision"] == revision and read(LOCK)["stage1"] == sha(GAP)
        raw, _, decision = locations(revision, "test")
        f = pd.read_csv(raw)
        assert set(f.rng).isdisjoint(set(frame.rng))
        d = decide(f, revision, "test")
        d["raw_sha256"] = sha(raw)
        assert d == read(decision)
    else:
        assert not LOCK.exists() and not list(OUT.glob("test_r*_v3.*"))
    c = chains(f)
    conditions = {}
    for group in ["learner", "layout", "seat"]:
        conditions[group] = (
            c.groupby(["method", "cost", group])[CORE]
            .mean()
            .reset_index()
            .to_dict("records")
        )
    failed = [t for t in d["screen"]["comparisons"] if t["other"] in VARIANTS]
    meta = dict(
        split=d["split"], revision=revision, opened_test=opened, seeds=list(SEEDS)
    )
    metrics = dict(
        **meta,
        results=d,
        dev_decisions=[
            dict(round=x["revision"], failed=failures(x), passed=x["screen"]["passed"])
            for x in rounds
        ],
    )
    ablations = dict(
        **meta,
        aggregate={m: d["aggregate"][m] for m in VARIANTS},
        paired=failed,
        zero=[t for t in d["screen"]["zero"] if t["other"] in VARIANTS],
    )
    stress = dict(
        **meta,
        strata=conditions,
        costs=list(COSTS),
        measure="balanced chain means",
        zero_work_chains=int(c.no_work.sum()),
        development_replays=audit_data(rounds),
    )
    return (rounds, opened, d, gap), dict(
        metrics=metrics, ablations=ablations, stress_test=stress
    )


def run(check):
    (rounds, opened, d, gap), results = bundles()
    for name, obj in results.items():
        p = OUT / f"{name}_v3.json"
        if check:
            assert read(p) == obj, p
        else:
            write(p, obj)
    text = report(d, rounds, gap, opened, results["stress_test"]["development_replays"])
    for path, body in [
        (OUT / "optimization_log_v3.md", log_text(rounds, opened)),
        (HERE.parent / "REPORT_v3.md", text),
        (HERE.parent / "REPORT.md", text),
    ]:
        if check:
            assert path.read_text() == body, path
        else:
            path.write_text(body)
    if not check:
        plots.gap(gap)
        plots.main(d["aggregate"], d["split"])
        plots.trajectory(d["aggregate"], d["split"])
        plots.ablation(d["aggregate"], d["split"])
    for name in ("main", "ablation", "long_horizon", "gap_diagnosis"):
        with Image.open(OUT / f"plot_{name}_v3.png") as im:
            assert all(abs(x - 300) < 0.01 for x in im.info["dpi"])
            im.verify()
    audit = OUT / "audit_v3.json"
    if check:
        assert read(audit) == manifest()
    else:
        write(audit, manifest())
    print(
        "verified" if check else "generated",
        d["split"],
        "round",
        d["revision"],
        "test opened",
        opened,
    )


if __name__ == "__main__":
    run("--verify" in sys.argv)
