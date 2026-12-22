"""Frozen MATH transfer splits, decision rule and paired estimates."""

from collections import Counter, defaultdict

import numpy as np

from .infer import digest
from .pilot_rules import PATHS
from .statistics import DRAWS, PRIMARY, SEARCHERS, TARGET, _holm, _intervals, _sign_flip

CONTROLS = ("Original", "Naive Holdout", "Bonferroni")
CONFIRM = (42, 123, 2026)
RULE = (
    "At least two distinct accepted workflow changes with positive OOD gain "
    "across at least two primary searchers, and strictly higher equal-weight "
    "primary OOD accuracy than Original, Naive Holdout and Bonferroni-64."
)


def split_transfer(tasks):
    """Allocate exactly one third by largest remainder within subject and level."""
    groups = defaultdict(list)
    for t in tasks:
        groups[t["subject"], t["level"]].append(t)
    if len({t["id"] for t in tasks}) != len(tasks) or len(groups) != 6:
        raise ValueError("transfer strata or identifiers")
    quota = {k: len(g) // 3 for k, g in groups.items()}
    extra = len(tasks) // 3 - sum(quota.values())
    order = sorted(groups, key=lambda k: (-(len(groups[k]) % 3), k))
    for k in order[:extra]:
        quota[k] += 1
    pilot, confirm = [], []
    for k, group in sorted(groups.items()):
        rows = sorted(group, key=lambda t: digest(["math-go-v1", t["id"]]))
        pilot.extend(rows[:quota[k]])
        confirm.extend(rows[quota[k]:])
    return pilot, confirm


def split_summary(tasks):
    return {
        "n": len(tasks),
        "id_order_sha256": digest([r["id"] for r in tasks]),
        "strata": dict(Counter(f"{r['subject']}/{r['level']}" for r in tasks)),
    }


def gate(results):
    if set(results) != set(SEARCHERS):
        raise ValueError("incomplete searchers")
    edges, searchers = set(), set()
    delta = dict.fromkeys(CONTROLS, 0)
    n = None
    for m in PRIMARY:
        trial = results[m]["paths"]
        if set(trial) != set(PATHS):
            raise ValueError("incomplete controllers")
        for v in trial.values():
            n = n or len(v["correct"])
            if len(v["correct"]) != n or not n or len(v["trajectory"]) != 10:
                raise ValueError("incomplete transfer results")
        for r in trial[TARGET]["trajectory"]:
            if r["accepted"] and r["ood_gain"] > 0:
                edges.add((r["incumbent"], r["selected"]))
                searchers.add(m)
        for c in CONTROLS:
            delta[c] += sum(trial[TARGET]["correct"]) - sum(trial[c]["correct"])
    passed = len(edges) >= 2 and len(searchers) >= 2 and min(delta.values()) > 0
    return {
        "decision": "GO" if passed else "NO-GO", "rule": RULE,
        "positive_distinct_edits": len(edges), "improving_searchers": sorted(searchers),
        "macro_delta": {k: v / (n * len(PRIMARY)) for k, v in delta.items()},
    }


def paired(runs):
    """Pool the four primary searchers without counting them as independent."""
    seeds = sorted(runs)
    if seeds != [17] and seeds != list(CONFIRM):
        raise ValueError("pilot and confirmation must be separate")
    if len({r["transfer_sha256"] for r in runs.values()}) != 1:
        raise ValueError("transfer panel mismatch")
    multi = len(seeds) > 1
    means, totals = {}, {}
    for policy in PATHS:
        totals[policy] = np.asarray([
            [runs[s]["results"][m]["paths"][policy]["correct"] for m in PRIMARY]
            for s in seeds
        ], dtype=int)
        means[policy] = float(totals[policy].mean())
    n = totals[TARGET].shape[-1]
    names, columns = [], []
    for c in PATHS:
        if c != TARGET:
            x = totals[TARGET] - totals[c]
            names.append(c)
            columns.append(x.sum((1, 2)) if multi else x[0].sum(0))
    scale = len(PRIMARY) * (n if multi else 1)
    ci = _intervals(columns, [scale] * len(names), 17042)
    raw = [_sign_flip(x) for x in columns]
    comparisons = {
        name: dict(delta=float(x.mean() / scale), ci95=interval, p=p, p_holm=h)
        for name, x, interval, p, h in zip(names, columns, ci, raw, _holm(raw), strict=True)
    }
    return {
        "seeds": seeds, "unit": "seed" if multi else "question", "n_questions": n,
        "bootstrap_draws": DRAWS, "test": "paired two-sided sign flip",
        "macro_means": means, "comparisons": comparisons,
    }


def render(summary, outcomes=None, decision=None):
    lines = [
        "# MATH transfer · " + ("seed 17 pilot" if decision else "locked confirmation"),
        "",
        f"Seeds {summary['seeds']} across {summary['n_questions']} held-out problems per seed. "
        "Primary estimates average AFlow, MIPROv2, TextGrad and ADAS equally. DGM is secondary.",
        "",
    ]
    if decision:
        lines += [
            f"**{decision['decision']}** under the [registered rule](../design.json).",
            "",
            f"{decision['positive_distinct_edits']} distinct beneficial deployments "
            f"across {len(decision['improving_searchers'])} primary searchers. {RULE}",
            "",
        ]
    lines += [
        "| Controller | Mean OOD | CERT minus control | Paired 95% CI | Holm p |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, mu in summary["macro_means"].items():
        if name == TARGET:
            lines.append(f"| {name} | {mu:.2%} | — | — | — |")
        else:
            r = summary["comparisons"][name]
            a, b = r["ci95"]
            lines.append(f"| {name} | {mu:.2%} | {r['delta']:+.2%} | "
                         f"[{a:+.2%}, {b:+.2%}] | {r['p_holm']:.4g} |")
    if outcomes:
        for m, result in outcomes.items():
            lines += [
                "", f"## {m}", "",
                f"Valid proposals {result['valid']}/50. Base OOD "
                f"{result['base']['pass_at_1']:.2%}.", "",
                "| Controller | OOD | Accepted | Improved | Regressed | Pairs | Cert tokens | OOD risk |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for name, p in result["paths"].items():
                lines.append(
                    f"| {name} | {p['accuracy']:.2%} | {p['accepted']} | {p['improved']} "
                    f"| {p['regressed']} | {p['pairs']} | {p['tokens']:,} | {p['risk']:.2%} |"
                )
    lines += [
        "", "## Scope", "",
        f"Paired percentile intervals resample the {summary['unit']} "
        f"({DRAWS:,} draws). Two-sided sign-flip tests assume symmetry of paired "
        "differences. Holm adjustment covers the seven aggregate contrasts. "
        "The pilot conditions on one search seed. Three confirmation seeds permit "
        "a minimum two-sided sign-flip p of 0.25. This limits significance claims.",
        "",
        "The controllers replay frozen proposals. Risk counts format and execution "
        "failures. Answer matching is lexical. Reused blocks are charged to each "
        "controller. These are matched-budget adaptations of search methods. "
        "See [protocol](../../../MATH_PILOT.md).",
    ]
    return "\n".join(lines) + "\n"
