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
FIGURES = ("main", "ablation", "stress", "pareto", "long_horizon")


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
        t.writerow(fields + ["episode", "reward", "soups", "drift", "alpha", "lambda"])
        for phase, _ in parts(report):
            for job in jobs(phase, key_for(report["sources"])):
                for layout, (method, budget) in product(c.LAYOUTS, c.specs()):
                    row = read(c.cell(job, layout, method, budget) / "complete.json")
                    prefix = [phase, job.seed, layout, method, budget]
                    for i, x in enumerate(row["trace"], 1):
                        t.writerow([*prefix, i, *x])
                    for key, records in row["records"].items():
                        for i, r in enumerate(records, 1):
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
    import math
    from collections import defaultdict

    with (out / "episodes_v2.csv").open() as f, (out / "training_v2.csv").open() as g:
        e, t = csv.reader(f), csv.reader(g)
        next(e)
        next(t)
        stages = {}
        for phase, part in parts(report):
            n = c.CONFIG[phase]
            grouped = defaultdict(list)
            all_chains = defaultdict(list)
            seeds = {m: {} for m in c.METHODS}
            swept = {}
            for seed in SEEDS:
                by_method = defaultdict(list)
                layouts = defaultdict(dict)
                swept[str(seed)] = {}
                for layout, (m, b) in product(c.LAYOUTS, c.specs()):
                    prefix = [phase, str(seed), layout, m, str(b)]
                    lag = 0.0
                    for i in range(n):
                        r = next(t)
                        if (
                            r[:6] != prefix + [str(i + 1)]
                            or len(r) != 11
                            or not all(map(math.isfinite, map(float, r[6:])))
                        ):
                            raise ValueError("Invalid training row")
                        if m in c.CONSTRAINED or m == "No-Implicit":
                            lag = min(
                                c.CONFIG["lag_max"],
                                max(
                                    0.0, lag + c.CONFIG["lag_rate"] * (float(r[8]) - b)
                                ),
                            )
                        if float(r[-2]) != c.shaping(i, n) or float(r[-1]) != lag:
                            raise ValueError("Training schedule changed")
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
                        if b == c.PRIMARY:
                            grouped[m, layout, h, rho].append(chain)
                            all_chains[m].append(chain)
                    if b == c.PRIMARY:
                        layouts[m].update(
                            {layout + "/" + k: v for k, v in average(local).items()}
                        )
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
            stages[phase] = {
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
                        layout=l,
                        proxy=h,
                        rho=r,
                        curve=curve(chains),
                        **average(summary(v) for v in chains),
                    )
                    for (m, l, h, r), chains in grouped.items()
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
    stress = {"split": phase, **recompute(report, out)}
    return {"metrics": metrics, "ablations": abl, "stress_test": stress}


def log_text(metrics):
    lines = [
        "# BASC development record",
        metrics["status"],
        "The [archived series](archive_eac9987/optimization_log_v2.md) precedes this protocol. "
        + NOTE,
        (
            "One new development panel. No adaptive changes after the panel started. "
            "Training uses the same initialization per seed and layout and the same number of leader updates. "
            "The starting coefficient on joint shaping is 1 and reaches zero at 65% of the training schedule. "
            "The [training trace](training_v2.csv) records sparse outcomes, shaping weights and post-update multipliers. "
            "The [deployment trace](episodes_v2.csv) contains all five episodes per partner."
        ),
        "## Decision rules",
        (
            "1. BASC-v2 must average more than 0.6 deliveries on each of the first four layouts in episode 1.\n"
            "2. No-Barrier must beat No-Implicit and all four unconstrained controls on both reward and deliveries.\n"
            "3. At budget 1 the full policy must be feasible and beat every feasible Lag control on reward. "
            "Every measured point for each Lag control must be covered by a full-policy point with no more drift "
            "and at least as much reward, including at least one strict improvement per control.\n"
            "4. Versus No-Barrier and every Lag control, require higher cumulative reward, more final deliveries and lower final drift."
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
        (c.FULL, strongest, "reward"),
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
            f"Its lowest mean was {min(full[l + '/soups'] for l in c.LAYOUTS):.2f} on {min(c.LAYOUTS, key=lambda l: full[l + '/soups']).replace('_', ' ')}."
        ),
        (
            f"**Implicit lookahead.** No-Barrier exceeded {len(gains)} of 4 unconstrained baselines on both initial endpoints. "
            f"It recorded {nb['reward']:.2f} reward and {nb['soups']:.3f} deliveries, versus {ni['reward']:.2f} and {ni['soups']:.3f} for No-Implicit."
        ),
        f"**Drift constraint.** At budget 1, BASC-v2 scored {full['reward']:.2f} with drift {full['drift']:.3f}."
        + best
        + f" BASC-v2 covered {len(covered)} of 4 control frontiers under the screening rule."
        + example,
        (
            f"**Persistent adaptation.** Five-game return was {full['long_horizon_reward']:.2f} for BASC-v2 and {nb['long_horizon_reward']:.2f} without the barrier. "
            f"Final deliveries were {full['final_ep_soups']:.3f} and {nb['final_ep_soups']:.3f}, with drift {full['final_ep_drift']:.3f} and {nb['final_ep_drift']:.3f}, respectively."
        ),
        "Selected paired differences at budget 1. The Lag comparator has the highest observed feasible reward. The screening rules use means and do not establish statistical significance.",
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
            "Training adds α times the sum of official `shaped_r_by_agent` to team sparse reward, with **α = max(0, 1 − t / [0.65 (T − 1)])** for zero-based rollout t. "
            "Learning uses reward divided by 20. Deployment has α = 0 throughout. Scores are unscaled official sparse returns. "
            "Soup counts include every recorded delivery, even if the recipe earns zero reward. Drift is the partner's first-half minus second-half "
            "pot additions and plate pickups per 100 steps. Negative drift means increasing activity."
        ),
        (
            "BASC-v2 uses a 20-step DiCE response estimate and eight Neumann products on the partner output-layer KL curvature with damping 0.5. "
            "The Barrier uses λ initially zero and updates it after each rollout by projecting λ + 0.025 × (drift − budget) into [0, 0.5]. "
            "No-Implicit keeps only this barrier. No-Barrier keeps only implicit lookahead. All Lag variants share this update. "
            "The primary budget is 1. Budgets 0 and 2 measure sensitivity. Unconstrained rows carry the primary run label for pairing."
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
        lines.append(f"![{role.replace('_', ' ')}](results/plot_{role}_v2.png)")
    lines += [
        "## Limits",
        (
            "The previous code already included fixed 0.25 shaping. The present study also changes initialization, state features and update budget. "
            "The gain in cooking skill cannot be assigned to annealing alone. FCP, MEP, COLE and LOLA-DiCE are reduced local implementations. "
            "Leader updates are matched. Population methods also use three 12-game self-play runs per population and COLE has extra payoff games. "
            "These methods train against different partner distributions. Training compute is consequently unequal. "
            "Proxies cannot establish actual human welfare or exploitation, and fewer events can reflect task completion. "
            "Five episodes and three measured budgets give limited coverage. Frontier plots display observed means without extrapolating a continuous optimum. "
            "The held-out design changes rollout randomness and budget but shares layouts, initializations and human training data. "
            "Only five training seeds contribute independent paired differences."
        ),
        (
            "See [episode outcomes](results/episodes_v2.csv), [training traces](results/training_v2.csv), [stress cells and curves](results/stress_test_v2.json), "
            "[ablations](results/ablations_v2.json) and [run fingerprints](results/v2/series.json)."
        ),
    ]
    return "\n\n".join(lines) + "\n"


def plots(out, metrics, stress):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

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
                s=50 + 45 * float(b),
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
    ax.legend(
        handles=handles, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False
    )
    ax.margins(0.12)
    fig.supxlabel(
        "Marker area increases with budget (0, 1, 2)     ·     Steps join nondominated observations within policy",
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
    data = np.array([[means[m][l + "/soups"] for l in c.LAYOUTS] for m in c.METHODS])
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
    files = [series, out / "episodes_v2.csv", out / "training_v2.csv"]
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
            k: series[k] for k in ("direction", "sources", "dev", "protocol", "config")
        }
        lock = series["freeze"]
        if (
            lock["dev_sha256"] != digest(json.dumps(dev, ensure_ascii=False))
            or lock["key"] != key_for(series["sources"])
            or lock["config"] != series["config"]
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
    print(
        "BASC",
        series["status"],
        "verified all cells, seeds, gates, paired tests, text and 5 figures",
    )
    return True
