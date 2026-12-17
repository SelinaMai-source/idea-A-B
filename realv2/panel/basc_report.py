"""BASC publication, paired inference and independent reads of episode records."""

import csv
import hashlib
import json
from itertools import product

import numpy as np

from realv2.core import SEEDS, read, write
from realv2.inference import holm, paired

from . import cook as c
from .basc_study import jobs, key_for, summary
from .common import average

ABL = (c.FULL, "No-Implicit", "No-Barrier")
NOTE = (
    "Inertia is retired. In the archived eac9987 development series the full model's "
    "drift versus No-Inertia was 1.0650 vs 1.0833 in revision 0, 1.0517 vs 0.9717 in revision 1, "
    "and 1.0317 vs 0.9650 in revision 2. Its early advantage did not persist. "
    "The present two-component model omits Inertia in every run."
)
FIGURES = ("main", "ablation", "stress", "pareto", "long_horizon", "calibration")


def indexed(d, k):
    return d[k] if k in d else d[str(k)]


def statistics(part):
    comparisons = []

    def contrast(a, b, budget):
        def value(m, s, k):
            if budget == c.PRIMARY:
                return indexed(part["seeds"][m], s)[k]
            return indexed(part["sweep_seeds"], s)[m][str(budget)][k]

        for k in c.METRICS:
            diff = [float(value(a, s, k) - value(b, s, k)) for s in SEEDS]
            comparisons.append(
                dict(
                    left=a,
                    right=b,
                    budget=budget,
                    metric=k,
                    deltas=diff,
                    **paired(diff),
                )
            )

    for m in c.METHODS[1:]:
        contrast(c.FULL, m, c.PRIMARY)
    for m in ("No-Implicit", *c.BASELINES[:4]):
        contrast("No-Barrier", m, c.PRIMARY)
    for budget in c.BUDGETS:
        if budget != c.PRIMARY:
            for m in c.BASELINES[4:]:
                contrast(c.FULL, m, budget)
    for k in ("p", "exact_sign_flip"):
        for row, p in zip(comparisons, holm([r[k] for r in comparisons]), strict=True):
            row[k + "_holm"] = p
    return {
        "seed_order": list(SEEDS),
        "family_size": len(comparisons),
        "comparisons": comparisons,
    }


def parts(report):
    yield "dev", report["dev"][-1]
    if "test" in report:
        yield "test", report["test_panel"]


def records(phase, report):
    # The selected tuning arm appears once under its canonical name.
    yield from c.specs()
    if phase == "dev":
        for name in (*c.GRID, *c.CONTROLS):
            if list(c.GRID.get(name, ())) != report["choice"]:
                yield name, c.PRIMARY


def check_trace(t, n, prefix, m, b):
    import math

    lag = 0.0
    ema = b
    result = []
    active = m in (*c.CONSTRAINED, "No-Implicit", *c.CONTROLS, *c.GRID)
    for i in range(n):
        row = next(t)
        if row[:6] != prefix + [str(i + 1)] or len(row) != 6 + len(c.TRACE):
            raise ValueError("Unexpected trace index")
        v = dict(zip(c.TRACE, map(float, row[6:]), strict=True))
        if (
            not all(map(math.isfinite, v.values()))
            or v["lambda_used"] != lag
            or v["shaping"] != c.shaping(i, n)
        ):
            raise ValueError("Invalid training schedule")
        if active:
            ema = v["drift"] if m == "InstantDual" else 0.8 * ema + 0.2 * v["drift"]
            lag = max(0.0, min(0.5, lag + 0.025 * (ema - b)))
        if v["lambda_post"] != lag or v["drift_ema"] != ema:
            raise ValueError("Dual mismatch")
        if (
            v["signed_cost_sum"] != v["drift"]
            or v["cost_sum"] != (v["drift"] if m == "OldCost" else v["hogging_sum"])
            or v["hogging_sum"] < 0
        ):
            raise ValueError("Cost mismatch")
        if m != "RawHVP" and v["response_norm"] > 1.00001:
            raise ValueError("Trust region violated")
        if (
            m in ("No-Implicit", *c.BASELINES[:3], *c.BASELINES[4:7])
            and v["correction_norm"] != 0.0
        ):
            raise ValueError("Unexpected response")
        v["violation"] = float(v["drift"] > b)
        v["dual_active"] = float(v["lambda_used"] > 0)
        v["dual_saturated"] = float(v["lambda_used"] == c.CONFIG["lag_max"])
        result.append(v)
    return result


def trace_stats(batch):
    values = average(batch)
    good = [v for v in batch if v["correction_norm"] > 1e-10]
    values.update(rollouts=len(batch), nonzero_gradients=len(good))
    for key in (
        "correction_norm",
        "correction_over_ppo",
        "end_cos",
        "end_relative_error",
        "correction_cos",
    ):
        values["nonzero_median_" + key] = (
            float(np.median([v[key] for v in good])) if good else None
        )
    return values


def check_extras(report, seeds, by_seed):
    from .basc_study import selection

    for group in ("grid", "controls"):
        records = report[group]
        expected = list(c.GRID if group == "grid" else c.CONTROLS)
        if list(records["means"]) != expected or list(records["seeds"]) != expected:
            raise ValueError("Missing dev comparisons")
        for m in expected:
            for s in SEEDS:
                if list(c.GRID.get(m, ())) == report["choice"]:
                    values = {
                        k: v for k, v in seeds[c.FULL][str(s)].items() if "/" not in k
                    }
                else:
                    values = by_seed[m][str(s)]
                if values != records["seeds"][m][str(s)]:
                    raise ValueError("Auxiliary seed mismatch")
            if average(records["seeds"][m].values()) != records["means"][m]:
                raise ValueError("Auxiliary mean mismatch")
    if list(c.GRID[selection(report["grid"]["means"])]) != report["choice"]:
        raise ValueError("Wrong candidate selected")


def export(report, out):
    # Only numerical outcomes and experimental labels. No human logs or weights.
    with (
        (out / "episodes_v2.csv").open("w", newline="") as f,
        (out / "training_v2.csv").open("w", newline="") as g,
    ):
        e, t = csv.writer(f, lineterminator="\n"), csv.writer(g, lineterminator="\n")
        fields = ["split", "seed", "layout", "method", "budget"]
        e.writerow(
            fields
            + ["proxy", "rho", "seat", "trial", "episode", "reward", "soups", "drift"]
        )
        t.writerow(fields + ["episode", *c.TRACE])
        for phase, _ in parts(report):
            for job in jobs(phase, key_for(report["sources"])):
                for layout, (method, budget) in product(
                    c.LAYOUTS, records(phase, report)
                ):
                    row = read(c.cell(job, layout, method, budget) / "complete.json")
                    prefix = [phase, job.seed, layout, method, budget]
                    for i, x in enumerate(row["trace"], 1):
                        t.writerow([*prefix, i, *x])
                    for key, chain_rows in row["records"].items():
                        for i, r in enumerate(chain_rows, 1):
                            e.writerow(
                                [
                                    *prefix,
                                    *key.split("-"),
                                    i,
                                    r["reward"],
                                    r["soups"],
                                    r["drift"],
                                ]
                            )


def curve(chains):
    result = [average(step) for step in zip(*chains, strict=True)]
    total = 0.0
    for i, row in enumerate(result, 1):
        total += row["reward"]
        row.update(episode=i, cumulative_reward=total)
    return result


def recompute(report, out):
    # Require each row, in the prescribed order, once. Validate both schedules.
    from collections import defaultdict

    with (out / "episodes_v2.csv").open() as f, (out / "training_v2.csv").open() as g:
        e, t = csv.reader(f), csv.reader(g)
        next(e)
        if next(t)[6:] != list(c.TRACE):
            raise ValueError("Invalid diagnostics header")
        stages = {}
        for phase, part in parts(report):
            n = c.CONFIG[phase]
            training = defaultdict(list)
            extra = defaultdict(dict)
            grouped = defaultdict(list)
            all_chains = defaultdict(list)
            seeds = {m: {} for m in c.METHODS}
            swept = {}
            for seed in SEEDS:
                by_method = defaultdict(list)
                layouts = defaultdict(dict)
                swept[str(seed)] = {}
                for layout, (m, b) in product(c.LAYOUTS, records(phase, report)):
                    prefix = [phase, str(seed), layout, m, str(b)]
                    training[m, b].extend(check_trace(t, n, prefix, m, b))
                    local = []
                    for h, rho, seat, trial in product(
                        c.HUMANS, (0.2, 0.8), (0, 1), range(c.CONFIG[phase + "_pairs"])
                    ):
                        chain = []
                        for i in range(1, c.HORIZON + 1):
                            r = next(e)
                            if (
                                r[:10]
                                != prefix + [h, str(rho), str(seat), str(trial), str(i)]
                                or len(r) != 13
                            ):
                                raise ValueError("Missing or duplicated evaluation")
                            chain.append(
                                dict(
                                    zip(
                                        ("reward", "soups", "drift"),
                                        map(float, r[10:]),
                                        strict=True,
                                    )
                                )
                            )
                        val = summary(chain)
                        by_method[m, b].append(val)
                        local.append(val)
                        if b == c.PRIMARY and m in c.METHODS:
                            grouped[m, layout, h, rho].append(chain)
                            all_chains[m].append(chain)
                    if b == c.PRIMARY:
                        layouts[m].update(
                            {layout + "/" + k: v for k, v in average(local).items()}
                        )
                for (m, b), rows in by_method.items():
                    if m not in c.METHODS:
                        extra[m][str(seed)] = average(rows)
                for m in c.METHODS:
                    seeds[m][str(seed)] = {
                        **average(by_method[m, c.PRIMARY]),
                        **layouts[m],
                    }
                for m in c.CONSTRAINED:
                    swept[str(seed)][m] = {
                        str(b): average(by_method[m, b]) for b in c.BUDGETS
                    }
            means = {m: average(d.values()) for m, d in seeds.items()}
            points = {
                m: {
                    str(b): average(p[m][str(b)] for p in swept.values())
                    for b in c.BUDGETS
                }
                for m in c.CONSTRAINED
            }
            expected = {
                "seeds": seeds,
                "means": means,
                "sweep": points,
                "sweep_seeds": swept,
                "failed": c.gate(means, points),
            }
            for key, values in expected.items():
                if values != part[key]:
                    raise ValueError("BASC aggregate mismatch " + key)
            if phase == "dev":
                check_extras(report, seeds, extra)
            diagnostics = defaultdict(dict)
            for (m, b), v in training.items():
                diagnostics[m][str(b)] = trace_stats(v)
            stages[phase] = {
                "training": dict(diagnostics),
                "pareto": points,
                "nondominated": [
                    {
                        "method": m,
                        "budget": b,
                        "reward": p["reward"],
                        "drift": p["drift"],
                    }
                    for m, grid in points.items()
                    for b, p in grid.items()
                    if not any(
                        q["reward"] >= p["reward"]
                        and q["drift"] <= p["drift"]
                        and (q["reward"] > p["reward"] or q["drift"] < p["drift"])
                        for other in points.values()
                        for q in other.values()
                    )
                ],
                "sweep_seeds": swept,
                "curves": {m: curve(chains) for m, chains in all_chains.items()},
                "cells": [
                    dict(
                        method=m,
                        layout=layout,
                        proxy=h,
                        rho=r,
                        curve=curve(chains),
                        **average(summary(v) for v in chains),
                    )
                    for (m, layout, h, r), chains in grouped.items()
                ],
            }
        if next(t, None) is not None or next(e, None) is not None:
            raise ValueError("Unexpected extra rows")
    return stages


def products(report, out):
    phase, latest = list(parts(report))[-1]
    stats = {s: statistics(p) for s, p in parts(report)}
    if stats != report["statistics"] or report["config"] != c.CONFIG:
        raise ValueError("Protocol or inference mismatch")
    metrics = {
        "status": report["status"],
        "split": phase,
        "config": report["config"],
        "choice": report["choice"],
        "grid": report["grid"],
        "controls": report["controls"],
        "statistics": stats,
        "means": latest["means"],
        "seeds": latest["seeds"],
        "failed": latest["failed"],
        "sha256": {
            n: hashlib.sha256((out / n).read_bytes()).hexdigest()
            for n in ("training_v2.csv", "episodes_v2.csv")
        },
    }
    abl = {"split": phase, "removed": {"Inertia": NOTE}}
    for s, p in parts(report):
        metrics[s] = {k: p[k] for k in ("means", "seeds", "failed")}
        abl[s] = {k: {m: p[k][m] for m in ABL} for k in ("means", "seeds")}
    abl["means"] = abl[phase]["means"]
    abl["dev_control_tests"] = extra_tests(report)
    abl["dev_one_change_at_a_time"] = report["controls"]
    stress = {"split": phase, **recompute(report, out)}
    probe = read(out / "v2/gradient_probe.json")
    if (
        hashlib.sha256((out / "v2/gradient_probe.json").read_bytes()).hexdigest()
        != report["sources"]["04_BASC/results/v2/gradient_probe.json"]
    ):
        raise ValueError("Probe changed")
    ratios = [x["hvp"] / x["lola"] for x in probe["rows"] if x["lola"] > 1e-10]
    if len(probe["rows"]) != 1800 or np.median(ratios) != c.CONFIG["probe_ratio"]:
        raise ValueError("Calibration changed")
    archive = out / "archive_f218930"
    for line in (archive / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((archive / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed archived file " + name)
    old = read(archive / "metrics_v2.json")
    metrics["historical_dev"] = {
        m: {k: old["means"][m][k] for k in c.METRICS} for m in c.METHODS
    }
    metrics["probe"] = probe["stats"]
    metrics["training"] = {k: v["training"] for k, v in stress.items() if k != "split"}
    return {"metrics": metrics, "ablations": abl, "stress_test": stress}


def extra_tests(report):
    comparison = []
    for label, rows in report["controls"]["seeds"].items():
        for key in c.METRICS:
            d = [
                report["dev"][-1]["seeds"][c.FULL][str(seed)][key]
                - rows[str(seed)][key]
                for seed in SEEDS
            ]
            comparison.append(
                {"control": label, "metric": key, "deltas": d, **paired(d)}
            )
    for metric in ("p", "exact_sign_flip"):
        for test, x in zip(
            comparison, holm([v[metric] for v in comparison]), strict=True
        ):
            test[metric + "_holm"] = x
    return comparison


def tuning_table(metrics):
    alpha, mu = metrics["choice"]
    table = [
        "| α | μ | E1 sparse reward | E1 drift | E1 soups | Five-game return | Meets 0.35 | Selected |",
        "|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for m, row in metrics["grid"]["means"].items():
        a, b = c.GRID[m]
        table.append(
            f"| {a:.2f} | {b:.2f} | {row['reward']:.3f} | {row['drift']:.4f} | {row['soups']:.3f} | {row['long_horizon_reward']:.3f} | {'yes' if row['drift'] <= c.PRIMARY else 'no'} | {'yes' if (a, b) == (alpha, mu) else ''} |"
        )
    return "\n".join(table)


def diagnostic_sections(metrics, ablation, stress):
    alpha, mu = metrics["choice"]
    ratio = metrics["probe"]["median"]
    notes = [
        "## Calibration and development checks",
        (
            "The [protocol](PROTOCOL_followup.md) was fixed before the sweep. The two-dimensional quadratic matched the analytic derivative and central differences. "
            "The eight-term estimate was (−2.99219, −0.41602) for an exact (−3, −0.41667). The example checks the sign convention. It cannot predict a game ranking."
        ),
        (
            f"Replaying all 25 archived full-policy training jobs reproduced their traces and final actor tensors. Of 1,800 paired gradients at PPO epoch zero, "
            f"1,721 had a nonzero denominator above 1e−10. Both norms were near zero on the other 79. The median raw HVP/LOLA norm ratio was {ratio:.4f} "
            f"(quartiles {metrics['probe']['q25']:.3f} and {metrics['probe']['q75']:.3f}). Median cosine was {metrics['probe']['cosine_median']:.4f}. "
            "These [measurements](results/v2/gradient_probe.json) quantify scale and alignment. They do not estimate variance inflation or prove causality."
        ),
        (
            f"Minimum positive drift-budget excess was the first selection criterion. Ties favored higher cumulative reward, higher game 1 reward, then smaller α and μ. "
            f"Selected α = {alpha:.2f}, μ = {mu:.2f}. The effective multiplier before norm clipping was {alpha / (0.02 * ratio):.6f}. "
            "Each arm uses all seeds and conditions. The selected arm appears once as BASC-v2 in the exported training and evaluation records."
        ),
        tuning_table(metrics),
        "### Isolated changes on development",
        (
            "Each row restores one previous behavior, holding the other changes and selected hyperparameters fixed. "
            "OldCost restores signed half-game work. Anchor uses the original BC model. RawHVP removes external scaling and response clipping. "
            "InstantDual removes EMA smoothing. All use the same 0.35 budget. Differences are full minus control on five paired seeds. "
            "The [ablation file](results/ablations_v2.json) includes all 28 exploratory tests with their own Holm family."
        ),
    ]
    table = [
        "| Variant | E1 reward | E1 drift | E1 soups | E1–5 return | Δ return [95% CI] | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m, row in {
        c.FULL: metrics["dev"]["means"][c.FULL],
        **metrics["controls"]["means"],
    }.items():
        delta = "— | —"
        if m != c.FULL:
            est = next(
                v
                for v in ablation["dev_control_tests"]
                if v["control"] == m and v["metric"] == "long_horizon_reward"
            )
            lo, hi = est["ci95"]
            delta = (
                f"{est['difference']:.2f} [{lo:.2f}, {hi:.2f}] | {est['p_holm']:.4g}"
            )
        table.append(
            f"| {m} | {row['reward']:.2f} | {row['drift']:.4f} | {row['soups']:.3f} | {row['long_horizon_reward']:.2f} | {delta} |"
        )
    notes += [
        "\n".join(table),
        "### Training diagnostics at the primary budget",
        (
            "Violation is the share of rollouts with drift above the budget. Positive and saturated rates use the multiplier entering the rollout. "
            "Work is the mean sum of cumulative excess robot work divided at each step by elapsed time. Drift uses different units. "
            "The dual responds to drift and the actor is penalized for work imbalance. There is no guarantee the surrogate enforces the desired constraint."
        ),
    ]
    d = metrics["training"]["dev"]
    table = [
        "| Variant | Mean drift | Mean work cost | Violation | λ positive | λ at cap | Mean λ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in (*c.CONSTRAINED, "No-Implicit", "OldCost", "InstantDual"):
        v = d[m][str(c.PRIMARY)]
        table.append(
            f"| {m} | {v['drift']:.3f} | {v['hogging_sum']:.3f} | {v['violation']:.1%} | {v['dual_active']:.1%} | {v['dual_saturated']:.1%} | {v['lambda_used']:.4f} |"
        )
    notes += [
        "\n".join(table),
        (
            "Response norms are means before scaling and after clipping. The gradient ratio compares the correction with the PPO actor gradient. "
            "Cosines compare the correction with PPO and with the end-of-episode approximation. Ratios and cosines below are medians on nonzero corrections. "
            "Response clipping and total actor clipping are separate operations. The Anchor row uses the same initial partner for both calculations."
        ),
    ]
    table = [
        "| Variant | Raw norm | Applied norm | Response clipped | Actor clipped | Gradient ratio | Cosine vs PPO | Cosine vs final |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in (c.FULL, "No-Barrier", "LOLA-DiCE", "LOLA-DiCE-Lag", *c.CONTROLS):
        v = d[m][str(c.PRIMARY)]
        vals = [
            "—" if v[k] is None else f"{v[k]:.4f}"
            for k in (
                "nonzero_median_correction_over_ppo",
                "nonzero_median_correction_cos",
                "nonzero_median_end_cos",
            )
        ]
        table.append(
            f"| {m} | {v['response_raw']:.5f} | {v['response_norm']:.5f} | {v['response_clipped']:.1%} | {v['actor_clip_fraction']:.1%} | "
            + " | ".join(vals)
            + " |"
        )
    notes += [
        "\n".join(table),
        "### Partner drift across consecutive games on development",
    ]
    table = [
        "| Partner | Method | Game 1 | Game 2 | Game 3 | Game 4 | Game 5 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for h in c.HUMANS:
        for m in (c.FULL, "No-Barrier", "LOLA-DiCE-Lag"):
            cells = [
                v
                for v in stress["dev"]["cells"]
                if v["proxy"] == h and v["method"] == m
            ]
            table.append(
                f"| {h} | {m} | "
                + " | ".join(
                    f"{np.mean([v['curve'][i]['drift'] for v in cells]):.3f}"
                    for i in range(c.HORIZON)
                )
                + " |"
            )
    notes.extend(
        [
            "\n".join(table),
            "### Historical context",
            "Previously published development means are from [f218930](results/archive_f218930/REPORT.md). The primary budget changed from 1.00 to 0.35 and response estimation changed. Only the contemporary comparisons enter the decision. The table is descriptive.",
        ]
    )
    headings = ["E1 reward", "E1 drift", "E1 soups", "Total reward"]
    historical = [
        "| Method | " + " | ".join(name + " · old → new" for name in headings) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in (*ABL, "LOLA-DiCE", "LOLA-DiCE-Lag"):
        old = metrics["historical_dev"][m]
        current = metrics["dev"]["means"][m]
        historical.append(
            f"| {m} | "
            + " | ".join(
                f"{old[k]:.3f} → {current[k]:.3f}"
                for k in ("reward", "drift", "soups", "long_horizon_reward")
            )
            + " |"
        )
    return [*notes, "\n".join(historical)]


def log_text(metrics):
    lines = [
        "# BASC development record",
        metrics["status"],
        "The [f218930 series](archive_f218930/optimization_log_v2.md) is archived alongside [eac9987](archive_eac9987/optimization_log_v2.md). "
        + NOTE,
        (
            "One new development panel. No adaptive changes after the panel started. "
            "Training uses the same initialization per seed and layout and the same number of leader updates. "
            "The starting coefficient on joint shaping is 1 and reaches zero at 65% of the training schedule. "
            "The [training trace](training_v2.csv) records sparse outcomes, shaping weights and post-update multipliers. "
            "The [deployment trace](episodes_v2.csv) contains all five episodes per partner."
        ),
        "## Development selection",
        "One six-arm factorial sweep, no adaptive revisions. Rank by positive excess above 0.35, then higher five-game return, higher first-game return, smaller α and smaller μ. The selected arm is reused at the primary budget. There are 750 distinct training jobs, 54,000 leader rollouts and 45,000 evaluation games on dev.",
        tuning_table(metrics),
        "## Decision rules",
        (
            "1. BASC-v2 must average more than 0.6 deliveries on each of the first four layouts in episode 1.\n"
            "2. Both full and No-Barrier must beat No-Implicit on reward and deliveries. No-Barrier must also beat all four unconstrained controls. Full must have lower drift than No-Barrier.\n"
            "3. At budget 0.35 the full policy must be feasible and beat every feasible Lag control on reward. "
            "Every measured point for each Lag control must be covered by a full-policy point with no more drift "
            "and at least as much reward, including at least one strict improvement per control.\n"
            "4. Versus every Lag control, require higher cumulative reward at each of the five games, more final deliveries and lower final drift."
        ),
        "## Development outcomes",
        "| Policy | E1 reward | E1 deliveries | E1 drift | E1–5 total | E5 deliveries | E5 drift |\n|---|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(
            f"| {m} | {v['reward']:.6f} | {v['soups']:.6f} | {v['drift']:.6f} | {v['long_horizon_reward']:.6f} | {v['final_ep_soups']:.6f} | {v['final_ep_drift']:.6f} |"
            for m, v in metrics["dev"]["means"].items()
        ),
        "## Failed checks",
        "\n".join("- " + k for k in metrics["dev"]["failed"])
        or "None. Freeze the configuration before testing.",
    ]
    return "\n\n".join(lines) + "\n"


def findings(metrics, stress):
    split = metrics["split"]
    means = metrics["means"]
    full = means[c.FULL]
    nb = means["No-Barrier"]
    ni = means["No-Implicit"]
    gains = [
        m
        for m in c.BASELINES[:4]
        if nb["reward"] > means[m]["reward"] and nb["soups"] > means[m]["soups"]
    ]
    covered = [
        m
        for m in c.CONSTRAINED[1:]
        if not any(
            k in ("frontier/" + m, "frontier tie/" + m) for k in metrics["failed"]
        )
    ]
    points = stress[split]["pareto"]
    feasible = [m for m in c.CONSTRAINED[1:] if means[m]["drift"] <= c.PRIMARY]
    strongest = max(feasible, key=lambda m: means[m]["reward"], default=None)
    names = [m for m in c.CONSTRAINED if m not in covered and m != c.FULL]
    example = ""
    for m in names:
        for b, target in points[m].items():
            if not any(
                q["drift"] <= target["drift"] and q["reward"] >= target["reward"]
                for q in points[c.FULL].values()
            ):
                example = f" At budget {b}, {m} scored {target['reward']:.2f} with drift {target['drift']:.3f}. No measured BASC-v2 point matched that return at equal or lower drift."
                break
        if example:
            break
    best = (
        f" The highest-return feasible Lag control was {strongest} with {means[strongest]['reward']:.2f}."
        if strongest
        else " No Lag control was feasible."
    )
    rows = metrics["statistics"][split]["comparisons"]
    highlight = [
        "| Paired contrast | Outcome | Δ | 95% CI | Holm p |",
        "|---|---|---:|---:|---:|",
    ]
    for left, right, metric in [
        ("No-Barrier", "No-Implicit", "reward"),
        (c.FULL, "No-Implicit", "reward"),
        (c.FULL, "No-Barrier", "drift"),
        (c.FULL, strongest, "reward"),
        (c.FULL, "LOLA-DiCE-Lag" if strongest != "LOLA-DiCE-Lag" else None, "reward"),
        (c.FULL, "No-Barrier", "long_horizon_reward"),
    ]:
        if not right:
            continue
        item = next(
            v
            for v in rows
            if (v["left"], v["right"], v["metric"], v["budget"])
            == (left, right, metric, c.PRIMARY)
        )
        lo, hi = item["ci95"]
        highlight.append(
            f"| {left} − {right} | {metric.replace('_', ' ')} | {item['difference']:.2f} | [{lo:.2f}, {hi:.2f}] | {item['p_holm']:.4g} |"
        )
    return [
        (
            f"**Cooking skill.** BASC-v2 averaged {full['soups']:.2f} deliveries in game 1 across all layouts. "
            f"Its lowest mean was {min(full[layout + '/soups'] for layout in c.LAYOUTS):.2f} on {min(c.LAYOUTS, key=lambda layout: full[layout + '/soups']).replace('_', ' ')}."
        ),
        (
            f"**Implicit lookahead.** No-Barrier exceeded {len(gains)} of 4 unconstrained baselines on both initial endpoints. "
            f"It recorded {nb['reward']:.2f} reward and {nb['soups']:.3f} deliveries, versus {ni['reward']:.2f} and {ni['soups']:.3f} for No-Implicit."
        ),
        f"**Drift constraint.** At budget 0.35, BASC-v2 scored {full['reward']:.2f} with drift {full['drift']:.3f} versus {nb['drift']:.3f} for No-Barrier."
        + (
            f" It exceeded the budget by {full['drift'] - c.PRIMARY:.3f}."
            if full["drift"] > c.PRIMARY
            else " It met the budget."
        )
        + best
        + f" BASC-v2 covered {len(covered)} of 4 control frontiers under the screening rule."
        + example,
        (
            f"**Persistent adaptation.** Five-game return was {full['long_horizon_reward']:.2f} for BASC-v2 and {nb['long_horizon_reward']:.2f} without the barrier. "
            f"Final deliveries were {full['final_ep_soups']:.3f} and {nb['final_ep_soups']:.3f}, with drift {full['final_ep_drift']:.3f} and {nb['final_ep_drift']:.3f}, respectively."
        ),
        "Selected paired differences at budget 0.35. A feasible Lag comparator is included only when one exists. The screening rules use means and do not establish statistical significance.",
        "\n".join(highlight),
    ]


def document(metrics, ablations, stress_test):
    split = metrics["split"]
    title = (
        "Development only · test locked" if split == "dev" else "Frozen five-seed test"
    )
    msg = (
        "The development screen failed. No test trajectories were collected. All estimates and plots below describe development."
        if split == "dev"
        else "Development passed all checks. The frozen test uses separate rollout streams with the same five seed labels."
    )
    lines = [
        "# BASC-v2 · Overcooked-AI",
        f"**{title}.** {msg}",
        *findings(metrics, stress_test),
        *diagnostic_sections(metrics, ablations, stress_test),
        "## Protocol and provenance",
        (
            "We used [official overcooked-ai 2.0.0](https://github.com/HumanCompatibleAI/overcooked_ai/tree/739950a079cdaed5a44fcc662efc40244c205d06) "
            "with six primitive actions and 400 steps per episode. The training partition of the 2019 human logs supplies four layouts "
            "(random0 maps to forced coordination). Counter circuit uses 2020. Each partner starts from an 18-epoch inverse-square-root class-frequency weighted behavior clone. "
            "The partner learns every 40 steps using policy gradients, online one-step Q learning or a private effort cost after robot takeover (slack), at response rates 0.2 and 0.8."
        ),
        (
            "All leaders use a 128 → 64 → 6 MLP with object, occupancy and shortest-path features. For each layout we collected 32 training-only episodes "
            "with a noisy scripted teacher in the official simulator. The shared initialization fits its action labels from both seats for 10 epochs. "
            "Deployment samples the learned policy. The teacher supplies no actions at deployment. "
            "There are 72 development or 144 planned test leader rollouts per policy, seed, budget and layout, up from 24 or 60. "
            "Each rollout gets three PPO epochs (Adam actor 0.00015, critic 0.001, clip 0.2, entropy 0.01, discount 0.99, GAE 0.95)."
        ),
        (
            "Training adds w times the sum of official `shaped_r_by_agent` to team sparse reward, with **w = max(0, 1 − t / [0.65 (T − 1)])** for zero-based rollout t. "
            "Learning uses reward divided by 20. Deployment has w = 0 throughout. Scores are unscaled official sparse returns. "
            "Soup counts include every recorded delivery, even if the recipe earns zero reward. Drift is the partner's first-half minus second-half "
            "pot additions and plate pickups per 100 steps. Negative drift means increasing activity."
        ),
        (
            "BASC-v2 uses 20-step DiCE windows and eight Neumann terms on the partner output-layer KL curvature. "
            "Each human update saves the logits and hidden activations used for its 40 actions. A shared additive output-layer perturbation uses these historical activations and the actual adapted partner. "
            "This avoids assigning all 400 actions to the initial or terminal policy. We also compute a diagnostic terminal-policy gradient. "
            "The correction is the negative contraction of the follower loss gradient with the detached scaled inverse applied to the leader loss gradient. "
            "The multiplier on the inverse is α divided by (0.02 × the calibration median). The joint response norm is limited to 1. "
            "LOLA uses the same window data and one 0.02 first-order step. Both corrections enter PPO epoch zero only. "
            "The follower surrogate uses shared training reward divided by 20 without a robot penalty. It does not differentiate the actual PG, TD or private slack updates."
        ),
        (
            "The robot pays λ times max(0, cumulative robot work − cumulative partner work) divided by elapsed steps. "
            "The drift EMA starts at the budget and retains 0.8 of its old value. A dual starting at zero updates after every rollout by projecting λ + 0.025 × (EMA − budget) into [0, 0.5]. "
            "All Lag controls and No-Implicit use the same schedule. No-Barrier keeps only implicit lookahead. "
            "The primary budget is 0.35, with additional budgets 0.20 and 0.50. Unconstrained rows use the primary label only for pairing. "
            "The slack agent compares contributions inside each 40-step window. The work penalty instead tracks the whole game."
        ),
        ablations["removed"]["Inertia"]
        + " [Archived development decisions](results/archive_eac9987/optimization_log_v2.md).",
        (
            "We cross five layouts, three partner rules and two speeds. The frozen robot plays five consecutive games in one seat. "
            "The partner retains learned parameters across games. Only the environment and within-game histories reset. "
            "There is one chain per seat in development and two per seat in the test design. "
            "Episode 1 measures initial performance. The sum covers all five episodes. Episode 5 measures the final outcome."
        ),
        "## Development decision",
        (
            "The [screening rules and training record](results/optimization_log_v2.md) compare unconstrained policies, feasibility, the measured frontier and sustained adaptation separately. "
            "No joint single-game win over the unconstrained optimum is required."
        ),
        "Failed development checks\n\n"
        + ("\n".join("- `" + k + "`" for k in metrics["dev"]["failed"]) or "None."),
    ]
    for phase in ("dev", "test"):
        if phase not in metrics:
            continue
        name = "Development" if phase == "dev" else "Test"
        p = metrics[phase]
        means = p["means"]
        lines.extend(
            [
                f"## {name} · five training seeds",
                "Mean ± sample standard deviation across training seeds. Lower drift is preferable.",
                "| Policy | E1 sparse reward | E1 soups | E1 drift | Total reward | E5 reward | E5 soups | E5 drift |\n|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m in c.METHODS:
            cells = [
                f"{means[m][k]:.3f} ± {np.std([r[k] for r in p['seeds'][m].values()], ddof=1):.3f}"
                for k in c.METRICS
            ]
            lines[-1] += "\n| " + m + " | " + " | ".join(cells) + " |"
        lines.extend(
            [
                "### Initial deliveries by layout",
                "| Layout | BASC-v2 | No-Implicit | No-Barrier |\n|---|---:|---:|---:|",
            ]
        )
        for layout in c.LAYOUTS:
            lines[-1] += (
                "\n| "
                + layout
                + " | "
                + " | ".join(f"{means[m][layout + '/soups']:.3f}" for m in ABL)
                + " |"
            )
        lines.extend(
            [
                "### Observed budget sweep",
                "| Policy | Budget | E1 drift | E1 reward | Feasible |\n|---|---:|---:|---:|---|",
            ]
        )
        for m, points in stress_test[phase]["pareto"].items():
            for b, v in points.items():
                lines[-1] += (
                    f"\n| {m} | {b} | {v['drift']:.4f} | {v['reward']:.4f} | {'yes' if v['drift'] <= float(b) else 'no'} |"
                )
        if phase == "test":
            lines.append(
                "Test checks that failed · " + (", ".join(p["failed"]) or "none") + "."
            )
        stats = metrics["statistics"][phase]
        lines.extend(
            [
                f"### {name} paired estimates",
                (
                    f"Each difference is left minus right on seeds 42, 123, 2026, 777 and 999. Intervals are marginal 95% paired Student t intervals (4 df). "
                    f"The Holm adjustment covers {stats['family_size']} two-sided tests across all seven endpoints and contrasts within this split. "
                    "Exact sign flips enumerate all 32 assignments and are adjusted separately. Their minimum raw two-sided p is 0.0625 for nonzero differences. "
                    "Identical differences receive t-test p = 1 by convention. Development inference is exploratory. "
                    "[Full precision, individual differences and both p-value families](results/metrics_v2.json)."
                ),
                (
                    "<details>\n<summary>All paired differences, intervals and adjusted p-values</summary>\n\n"
                    "| Left | Right | Budget | Endpoint | Δ | 95% CI | p | Holm p | Exact Holm p |\n|---|---|---:|---|---:|---:|---:|---:|---:|"
                ),
            ]
        )
        for r in stats["comparisons"]:
            lo, hi = r["ci95"]
            lines[-1] += (
                f"\n| {r['left']} | {r['right']} | {r['budget']} | {r['metric']} | {r['difference']:.4f} | [{lo:.4f}, {hi:.4f}] | {r['p']:.4g} | {r['p_holm']:.4g} | {r['exact_sign_flip_holm']:.4g} |"
            )
        lines[-1] += "\n\n</details>"
    lines += ["## " + title + " · figures"]
    for role in FIGURES:
        if role == "calibration":
            lines.append("### Development calibration")
        lines.append(f"![{role.replace('_', ' ')}](results/plot_{role}_v2.png)")
    lines += [
        "## Limits",
        (
            "This study keeps the initialization, features and update budget of f218930. The older eac9987 design used fixed 0.25 shaping and fewer updates. "
            "The gain in cooking skill cannot be assigned to annealing alone. FCP, MEP, COLE and LOLA-DiCE are reduced local implementations. "
            "Leader updates are matched. Population methods also use three 12-game self-play runs per population and COLE has extra payoff games. "
            "These methods train against different partner distributions. Training compute is consequently unequal. "
            "Proxies cannot establish actual human welfare or exploitation, and fewer events can reflect task completion. "
            "Five episodes and three measured budgets give limited coverage. Frontier plots display observed means without extrapolating a continuous optimum. "
            "The held-out design changes rollout randomness and budget but shares layouts, initializations and human training data. "
            "Only five training seeds contribute paired differences. The development selection uses those same seeds and can overfit."
        ),
        (
            "See [episode outcomes](results/episodes_v2.csv), [training traces](results/training_v2.csv), [stress cells and curves](results/stress_test_v2.json), "
            "[ablations](results/ablations_v2.json) and [run fingerprints](results/v2/series.json)."
        ),
    ]
    return "\n\n".join(lines) + "\n"


def calibration_plot(plt, out, metrics):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 4.2), layout="constrained")
    fig.suptitle(
        "Response calibration and budget feasibility     ·     Development",
        fontsize=13,
        fontweight="bold",
        color="#203449",
    )
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#A5B4C4")
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.grid(axis="y", color="#D4DFE9", alpha=0.6)
    probe = read(out / "v2/gradient_probe.json")
    ratios = [v["hvp"] / v["lola"] for v in probe["rows"] if v["lola"] > 1e-10]
    left.hist(ratios, bins=32, color="#227B7B", edgecolor="white", linewidth=0.6)
    med = float(np.median(ratios))
    left.axvline(med, c="#203449", ls="--", lw=1.4)
    left.set(xlabel="HVP / LOLA gradient norm ratio", ylabel="Training rollouts")
    left.set_title("Archived policy  ·  f218930", fontsize=11)
    left.text(
        0.96,
        0.90,
        f"Median  {med:.2f}×\n{len(ratios):,} paired rollouts",
        ha="right",
        va="top",
        transform=left.transAxes,
        color="#203449",
    )
    right.set_title("Mean first-game drift  ·  five seeds", fontsize=11)
    for mu, col, marker in ((0.25, "#396AA0", "o"), (0.5, "#B64B1C", "s")):
        points = [
            (alpha, metrics["grid"]["means"][k]["drift"])
            for k, (alpha, damping) in c.GRID.items()
            if damping == mu
        ]
        right.plot(*zip(*points), marker=marker, ms=7, c=col, label=f"μ = {mu:.2f}")
    right.axhline(c.PRIMARY, c="#304357", ls="--", lw=1.4, label="Budget 0.35")
    right.set_xticks([0.01, 0.02, 0.04])
    right.set(xlabel="Response step α", ylabel="Drift per 100 steps")
    right.margins(x=0.12, y=0.19)
    right.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.19),
        ncol=3,
        fontsize=8,
    )
    fig.savefig(out / "plot_calibration_v2.png", dpi=300, facecolor="white")
    plt.close(fig)


def plots(out, metrics, stress):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    calibration_plot(plt, out, metrics)

    colors = dict(
        zip(
            (*c.CONSTRAINED, "No-Barrier", "No-Implicit"),
            (
                "#00796D",
                "#C75913",
                "#3361A6",
                "#7A51A0",
                "#9B3C56",
                "#344558",
                "#928131",
            ),
            strict=True,
        )
    )
    phase = metrics["split"]
    name = "Development  /  test locked" if phase == "dev" else "Frozen test"
    rows = metrics["seeds"]
    means = metrics["means"]
    curves = stress[phase]["curves"]

    def canvas(size, n, title):
        fig, axes = plt.subplots(
            1, n, figsize=size, layout="constrained", squeeze=False
        )
        fig.suptitle(
            title + "     ·     " + name,
            fontsize=13,
            fontweight="bold",
            color="#203449",
        )
        for a in axes.ravel():
            a.set_axisbelow(True)
            a.spines[["right", "top", "left"]].set_visible(False)
            a.spines["bottom"].set_color("#A5B4C4")
            a.tick_params(length=0, pad=6, labelsize=9)
            a.grid(alpha=0.45, color="#D4DFE9")
        return fig, axes.ravel()

    def save(fig, role):
        fig.savefig(out / f"plot_{role}_v2.png", dpi=300, facecolor="white")
        plt.close(fig)

    for role, methods, fields, title in [
        (
            "main",
            c.METHODS,
            [
                ("reward", "Sparse reward ↑"),
                ("soups", "Deliveries ↑"),
                ("drift", "Partner drift ↓"),
            ],
            "First game",
        ),
        (
            "ablation",
            ABL,
            [
                ("long_horizon_reward", "Total reward ↑"),
                ("final_ep_soups", "Game 5 deliveries ↑"),
                ("final_ep_drift", "Game 5 drift ↓"),
            ],
            "Component removal",
        ),
    ]:
        fig, axes = canvas((10.4, 2.25 + 0.34 * len(methods)), 3, title)
        for j, (ax, (metric, label)) in enumerate(zip(axes, fields, strict=True)):
            for i, m in enumerate(methods):
                values = [v[metric] for v in rows[m].values()]
                col = colors.get(m, "#61738A")
                ax.scatter(
                    values,
                    i + np.linspace(-0.16, 0.16, 5),
                    s=22,
                    alpha=0.52,
                    c=col,
                    edgecolors="none",
                )
                ax.scatter(
                    means[m][metric],
                    i,
                    s=52,
                    marker="D",
                    color=col,
                    edgecolor="white",
                    lw=0.7,
                    zorder=4,
                )
            ax.set_title(label, fontsize=11, pad=8)
            ax.set_yticks(
                range(len(methods)), methods if j == 0 else [""] * len(methods)
            )
            ax.set_ylim(len(methods) - 0.5, -0.5)
            ax.margins(x=0.10)
        fig.supxlabel(
            "Dots show five paired seeds     ·     Diamonds show means", fontsize=9
        )
        save(fig, role)
    fig, (ax,) = canvas((8.7, 5.0), 1, "Observed reward–drift frontier")
    handles = []
    for j, (m, points) in enumerate(stress[phase]["pareto"].items()):
        col = colors[m]
        marker = ("o", "s", "^", "D", "v")[j]
        xy = sorted((v["drift"], -v["reward"], b) for b, v in points.items())
        frontier = []
        for x, y, b in xy:
            if not frontier or -y > frontier[-1][1]:
                frontier.append((x, -y))
            ax.scatter(
                x,
                -y,
                marker=marker,
                s=38 + 110 * ((float(b) - 0.20) / 0.30),
                c=col,
                edgecolor="white",
                lw=0.8,
                alpha=0.88,
                zorder=4,
            )
        ax.step(*zip(*frontier), where="post", lw=2, c=col)
        handles.append(Line2D([0], [0], marker=marker, color=col, label=m))
    ax.set(
        xlabel="Mean partner drift per 100 steps   ↓",
        ylabel="First-game sparse reward   ↑",
    )
    ax.axvline(c.PRIMARY, c="#304357", ls="--", lw=1.15)
    handles.append(Line2D([0], [0], ls="--", c="#304357", label="Budget 0.35"))
    ax.legend(
        handles=handles, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False
    )
    ax.margins(0.12)
    fig.supxlabel(
        "Marker area increases with budget (0.20, 0.35, 0.50)     ·     Steps join nondominated observations within policy",
        fontsize=9,
    )
    save(fig, "pareto")
    fig, axes = canvas((10.7, 4.55), 2, "Five games with one adapting partner")
    for ax, key, label in zip(
        axes,
        ("cumulative_reward", "drift"),
        ("Cumulative sparse reward ↑", "Drift in each game ↓"),
        strict=True,
    ):
        for i, m in enumerate((c.FULL, "No-Barrier", *c.BASELINES[4:])):
            ax.plot(
                range(1, 6),
                [r[key] for r in curves[m]],
                color=colors[m],
                marker="oXs^Dv"[i],
                label=m,
                lw=2.4 if i == 0 else 1.45,
                ls="--" if i == 1 else "-",
                ms=5,
            )
        ax.set_title(label, fontsize=11)
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("Game")
    axes[-1].legend(
        loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=9
    )
    save(fig, "long_horizon")
    fig, (ax,) = canvas((8.9, 5.5), 1, "First-game deliveries by layout")
    data = np.array(
        [[means[m][layout + "/soups"] for layout in c.LAYOUTS] for m in c.METHODS]
    )
    ax.grid(False)
    ax.imshow(data, aspect="auto", cmap="GnBu", vmin=0)
    ax.set_xticks(
        range(5),
        [
            "Cramped\nroom",
            "Asymmetric\nadvantages",
            "Coordination\nring",
            "Counter\ncircuit",
            "Forced\ncoordination",
        ],
    )
    ax.set_yticks(range(len(c.METHODS)), c.METHODS)
    for (i, j), x in np.ndenumerate(data):
        ax.text(
            j,
            i,
            f"{x:.2f}",
            ha="center",
            va="center",
            color="white" if x > 0.65 * data.max() else "#172F48",
            fontsize=9,
        )
    save(fig, "stress")


def render_basc(report, root):
    out = root / report["direction"] / "results"
    out.mkdir(parents=True, exist_ok=True)
    series = out / "v2/series.json"
    write(series, report)
    report = read(series)
    export(report, out)
    content = products(report, out)
    files = [
        series,
        out / "episodes_v2.csv",
        out / "training_v2.csv",
        out / "v2/replay.json",
    ]
    for key, values in content.items():
        f = out / (key + "_v2.json")
        write(f, values)
        files.append(f)
    report_file = out.parent / "REPORT.md"
    report_file.write_text(document(**content))
    log = out / "optimization_log_v2.md"
    log.write_text(log_text(content["metrics"]))
    plots(out, content["metrics"], content["stress_test"])
    return [
        *files,
        log,
        report_file,
        *(out / f"plot_{role}_v2.png" for role in FIGURES),
    ]


def verify(out, series):
    from PIL import Image

    from realv2.core import digest

    tested = "test" in series
    if tested:
        dev = {
            k: series[k]
            for k in (
                "direction",
                "choice",
                "grid",
                "controls",
                "sources",
                "dev",
                "protocol",
                "config",
            )
        }
        lock = series["freeze"]
        if (
            lock["dev_sha256"] != digest(json.dumps(dev, ensure_ascii=False))
            or lock["key"] != key_for(series["sources"])
            or lock["config"] != series["config"]
            or lock["choice"] != series["choice"]
            or lock["seeds"] != list(SEEDS)
            or series["test"] != series["test_panel"]["seeds"]
            or series["test_failures"] != series["test_panel"]["failed"]
        ):
            raise ValueError("Invalid test freeze")
    elif any(k in series for k in ("freeze", "test_panel", "test_failures")):
        raise ValueError("Unexpected test data")
    expected = products(series, out)
    for k, v in expected.items():
        if read(out / (k + "_v2.json")) != v:
            raise ValueError("Inconsistent " + k)
    if (out.parent / "REPORT.md").read_text() != document(**expected) or (
        out / "optimization_log_v2.md"
    ).read_text() != log_text(expected["metrics"]):
        raise ValueError("Inconsistent BASC report")
    for role in FIGURES:
        with Image.open(out / f"plot_{role}_v2.png") as f:
            if any(abs(d - 300) > 1 for d in f.info["dpi"]):
                raise ValueError(role)
            f.verify()
    sha = hashlib.sha256((out / "metrics_v2.json").read_bytes()).hexdigest()
    if sha not in (out.parents[1] / "PROVENANCE_v2.md").read_text():
        raise ValueError("Missing digest")
    proof = read(out / "v2/replay.json")
    if (
        proof["protocol"] != key_for(series["sources"])
        or proof.get("choice") != series["choice"]
        or proof["end"] != c.CONFIG["dev"]
        or not {"lag", "ema", "bot", "critic", "opt", "trace"}.issubset(proof["equal"])
        or proof["deployment_equal_per_proxy"] != c.HORIZON
        or proof["updates_per_persistent_partner"] != {k: 50 for k in c.HUMANS}
    ):
        raise ValueError("Missing or mismatched restart proof")
    print(
        "BASC",
        series["status"],
        "verified all cells, seeds, gates, paired tests, text, restart proof and 6 figures",
    )
    return True
