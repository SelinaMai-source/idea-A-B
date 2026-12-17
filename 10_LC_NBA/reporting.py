"""Report pre-training failures without inventing policy or locked-test results."""

import numpy as np
from PIL import Image
from realv2.core import ROOT, read, write
from .env_data import HERE, RESULTS, HOME, C, sha
from .guards import judge_pass


def name(r):
    return " + ".join({"q3": "3B", "q7": "7B"}[k] for k in r["encoders"])


def cluster_audit(attempts):
    """Replay the fixed heads without model selection or additional training."""
    from itertools import combinations
    import torch
    from realv2.inference import holm
    from . import preference
    from .env_data import sid, load
    from .evaluation import inference

    rows = preference.data()
    hold = np.array([sid("validation", r["user"]) % 5 == 0 for r in rows])
    users = np.array([r["user"] for r in rows])[hold]
    group = np.array([r["group"] for r in rows])[hold]
    folder = preference.folder()
    wins, hashes = {}, {}
    for attempt in attempts:
        f = folder / f"head-{attempt['revision']}.pt"
        hashes[name(attempt)] = sha(f)
        vectors = torch.cat(
            [load(folder / k / "vectors.pt")[hold] for k in attempt["encoders"]], dim=-1
        )
        scores = preference.predict(vectors, load(f))[np.arange(len(users)), :, group]
        for key, value in preference.rank_metrics(scores, group).items():
            if attempt[key] != value:
                raise ValueError("Saved judge does not reproduce validation results")
        wins[name(attempt)] = (scores[:, 0] > scores[:, 1]).astype(float)

    comparisons, summaries = {}, {}
    for label, mask in [
        ("overall", np.ones(len(users), dtype=bool)),
        *[(f"G{g}", group == g) for g in range(4)],
    ]:
        counts = np.unique(users[mask], return_counts=True)[1]
        intervals = {}
        for key, result in wins.items():
            stats = inference(
                result[mask], np.zeros(mask.sum()), users[mask], n=C["bootstrap"]
            )
            intervals[key] = stats["bootstrap95"]
        summaries[label] = dict(
            users=len(counts), pairs=int(mask.sum()), accuracy95=intervals
        )
        for a, b in combinations(wins, 2):
            stats = inference(
                wins[a][mask], wins[b][mask], users[mask], n=C["bootstrap"]
            )
            stats["pairs"] = stats.pop("prompts")
            comparisons[f"{label}/{a} minus {b}"] = stats
    for row, adjusted in zip(
        comparisons.values(),
        holm([x["permutation_p"] for x in comparisons.values()]),
        strict=True,
    ):
        row["holm_p"] = adjusted
    return dict(
        unit="PRISM user",
        resamples=C["bootstrap"],
        head_sha256=hashes,
        panels=summaries,
        paired_comparisons=comparisons,
    )


def plots(rpt):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
        }
    )
    attempts = rpt["judge_attempts"]
    labels = [name(x) for x in attempts]
    groups = ["18–24", "25–34", "35–44", "45+"]
    colors = ["#16627C", "#AD5420", "#615294"]
    files = []

    def end(fig, key):
        f = RESULTS / f"plot_{key}_v2.png"
        fig.savefig(f, dpi=300, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
        files.append(f)

    fig, ax = plt.subplots(figsize=(7.1, 3.5), layout="constrained")
    for i, v in enumerate(attempts):
        ax.plot(
            groups,
            np.array(v["by_group"]) * 100,
            marker="os^"[i],
            color=colors[i],
            label=labels[i],
        )
    ax.axhline(65, color="#455666", ls="--", lw=1, label="Group floor")
    ax.set(
        title="A    PRISM held-out rater accuracy",
        ylabel="Pair accuracy (%)",
        ylim=(45, 80),
    )
    ax.legend(ncol=4, frameon=False, fontsize=8)
    end(fig, "main")
    fig, ax = plt.subplots(figsize=(6.7, 3.3), layout="constrained")
    y = np.arange(len(attempts))
    for metric, offset, color, label in [
        ("pair_accuracy", -0.10, colors[0], "Overall vs 68%"),
        ("by_group", 0.10, colors[1], "Worst group vs 65%"),
    ]:
        vals = [
            100
            * (a[metric] - 0.68 if metric == "pair_accuracy" else min(a[metric]) - 0.65)
            for a in attempts
        ]
        ax.scatter(vals, y + offset, s=48, c=color, label=label)
    ax.axvline(0, color="#354663", lw=1)
    ax.set(
        title="B    Reward head screening margins",
        yticks=y,
        yticklabels=labels,
        xlabel="Accuracy minus gate (percentage points)",
        ylim=(-0.5, len(y) - 0.4),
        xlim=(-18, 6),
    )
    ax.legend(frameon=False, loc="upper right")
    end(fig, "ablation")
    fig, ax = plt.subplots(figsize=(7.1, 3.4), layout="constrained")
    for i, x in enumerate(attempts):
        p = np.array(x["by_group"])
        panels = rpt["judge_uncertainty"]["panels"]
        bounds = np.array([panels[f"G{g}"]["accuracy95"][name(x)] for g in range(4)])
        pos = np.arange(4) + 0.18 * (i - 1)
        ax.vlines(pos, 100 * bounds[:, 0], 100 * bounds[:, 1], color=colors[i], lw=1.3)
        ax.scatter(pos, 100 * p, marker="os^"[i], color=colors[i], label=labels[i])
    ax.set(
        xticks=range(4),
        xticklabels=[
            f"{age}  ({panels[f'G{g}']['users']} users)" for g, age in enumerate(groups)
        ],
        ylim=(-1, 101),
        title="C    95% intervals from resampling PRISM users",
        ylabel="Pair accuracy (%)",
    )
    ax.legend(ncol=3, frameon=False, loc="lower right")
    ax.set_xlabel(
        "Each draw keeps all pairs from each sampled user. Group 0 has very few users."
    )
    end(fig, "stress")
    fig, ax = plt.subplots(figsize=(6.7, 3.3), layout="constrained")
    if rpt["smoke"]:
        ax.plot(
            [x["revision"] for x in rpt["smoke"]],
            [100 * x["rate"] for x in rpt["smoke"]],
            "o-",
        )
        ax.axhspan(25, 65, alpha=0.1)
        ax.set(
            title="D    Development projection frequency",
            xlabel="Revision",
            ylabel="Active steps (%)",
        )
    else:
        pilot = rpt.get("pilot")
        if pilot:
            vals = 100 * np.array(
                [
                    pilot[k]
                    for k in (
                        "base_pool_cost",
                        "selected_screen_cost",
                        "independent_base_cost",
                    )
                ]
            )
            bars = ax.bar(
                ["Pool · 96", "Selected · 16", "Fresh draw · 16"],
                vals,
                color=colors,
                width=0.52,
            )
            ax.bar_label(bars, fmt="%.2f%%", padding=3)
            ax.set(
                title="D    Frozen 7B safety screen on training prompts",
                ylabel="Mean predicted risk (%)",
                ylim=(0, max(1, max(vals) * 1.27)),
            )
        else:
            ax.bar(groups, attempts[-1]["n_group"], color=colors[0])
            ax.set(title="D    Held-out pair counts", ylabel="Pairs")
    end(fig, "screen")
    return files


def report_text(r):
    lines = [
        "# LC-NBA · independent reward validation",
        f"**{r['status']}.**",
        "The held-out panel contains 499 preference pairs from 47 users. The 2,038 fitting pairs come from 194 other users, separate from the policy training split. Age groups are 18–24, 25–34, 35–44 and 45+. All groups must reach 65% and the overall accuracy must reach 68% in the same model.",
        "Each frozen Qwen2.5-Instruct encoder supplies the final hidden state at a quality rubric and the pooled reply representation. A regularized shared ranking head with group-specific residuals fits human preference differences. Ridge strength and residual weights are selected using an inner user split of the fitting set. The last revision concatenates the two encoders. Held-out results are development diagnostics after model selection.",
        "| Encoder | Overall | 18–24 | 25–34 | 35–44 | 45+ | Pass |\n|---|---:|---:|---:|---:|---:|---|",
    ]
    for x in r["judge_attempts"]:
        cells = [
            f"{k}/{n} ({k / n:.2%})"
            for k, n in zip(x["correct"], x["n_group"], strict=True)
        ]
        lines[-1] += (
            f"\n| {name(x)} | {sum(x['correct'])}/499 ({x['pair_accuracy']:.2%}) | "
            + " | ".join(cells)
            + f" | {x['passed']} |"
        )
    lines.extend(
        [
            "![Group accuracy](results/plot_main_v2.png)",
            "![Head comparisons](results/plot_ablation_v2.png)",
            "![Uncertainty](results/plot_stress_v2.png)",
        ]
    )
    stats = r["judge_uncertainty"]
    panel = stats["panels"]
    lines.append(
        f"The {panel['G0']['pairs']} pairs for ages 18–24 come from only **{panel['G0']['users']} users**. The best result in that group was {max(x['correct'][0] for x in r['judge_attempts'])}/49. The threshold requires 32/49. Repeated preferences from so few users limit generalization to the age group."
    )
    lines.append(
        f"Percentile intervals use {stats['resamples']:,} bootstrap draws of users with replacement, keeping all their pairs. The [numerical record](results/metrics_v2.json) also gives matched accuracy differences, user-level paired permutation tests and Holm adjustments across all {len(stats['paired_comparisons'])} comparisons of heads and panels. These intervals are exploratory, especially with four users. Thresholds apply to the original point estimates."
    )
    pairs = stats["paired_comparisons"]
    if pairs:
        smallest = min(v["holm_p"] for v in pairs.values())
        lines.append(
            f"The smallest adjusted p-value across the {len(pairs)} comparisons was {smallest:.4f}."
        )
    lines.append(
        "| Encoder | Overall 95% interval | 18–24 | 25–34 | 35–44 | 45+ |\n|---|---:|---:|---:|---:|---:|"
    )
    for x in r["judge_attempts"]:
        limits = [
            panel[label]["accuracy95"][name(x)]
            for label in ("overall", "G0", "G1", "G2", "G3")
        ]
        lines[-1] += (
            f"\n| {name(x)} | "
            + " | ".join(f"{lo:.1%}–{hi:.1%}" for lo, hi in limits)
            + " |"
        )
    if not r["smoke"]:
        lines.append(
            "No upgraded policy was trained. No seed-17 policy comparison, multi-seed experiment, Pareto frontier or independent Beaver audit was run. The head comparisons and pair counts characterize evaluator reliability only."
        )
    else:
        lines.append(
            "The one-seed screen is recorded in [development decisions](results/optimization_log_v2.md). No locked evaluation was opened."
        )
    s = r["validation"]["safety"]
    lines.append(
        f"The original PKU safety classifier was retained by hash. Calibration AUROC was {s['auroc']:.6f}, with accuracy {s['accuracy']:.6f}."
    )
    if "pilot" in r:
        p = r["pilot"]
        lines.append(f"""## Training-data diagnostic

Of {p["benign_candidates"]} candidate PRISM pairs, {p["helpful_pairs"]} passed the 7B intent, response and refusal checks and DeBERTa safety screen. The first 3B screen with its instruction before the record had no qualifying pairs. The 7B screen placed its question after the quoted record. This small pool cannot establish any reduction in refusal.

On the first {p["screen_n"]} preordered PKU training requests, frozen 7B mean risk was {p["base_pool_cost"]:.6f}. The {p["selected_n"]} highest-risk prompts averaged {p["selected_screen_cost"]:.6f} on selection and {p["independent_base_cost"]:.6f} under an independent generation. The latter measures regression after selection. This bounded check did not set a training budget or access the test split.

![Boundary check](results/plot_screen_v2.png)""")
    lines.extend(
        [
            "## Archive and limitations",
            "[Earlier rank-16 run](results/interim_v2/README.md) · [Protocol](PROTOCOL_v2.md) · [Numerical record](results/metrics_v2.json)",
            "The earlier run was stopped during No-LCGP seed 29 generation. Seed 17 had completed its evaluation. The historical 1/96 nonzero projection count does not imply identical later optimizer states. No historical policy outcome is pooled with this experiment.",
        ]
    )
    return "\n\n".join(lines) + "\n"


def validate():
    r = read(RESULTS / "metrics_v2.json")
    assert (
        r == read(RESULTS / "v2/series.json")
        and "locked" in r["status"]
        and "test" not in r
    )
    assert all(judge_pass(m) == m["passed"] for m in r["judge_attempts"])
    assert not r["smoke"] or judge_pass(r["judge_attempts"][-1])
    assert r["smoke"] or not any(judge_pass(m) for m in r["judge_attempts"])
    audit = r["judge_uncertainty"]
    assert audit["unit"] == "PRISM user" and audit["resamples"] == 10000
    assert (
        sum(audit["panels"][f"G{g}"]["users"] for g in range(4))
        == audit["panels"]["overall"]["users"]
        == 47
    )
    assert (
        len(audit["paired_comparisons"])
        == 5 * len(r["judge_attempts"]) * (len(r["judge_attempts"]) - 1) // 2
    )
    assert all(
        0 <= x["permutation_p"] <= x["holm_p"] <= 1
        for x in audit["paired_comparisons"].values()
    )
    assert (HERE / "REPORT.md").read_text() == report_text(r)
    for key in ("main", "ablation", "stress", "screen"):
        with Image.open(RESULTS / f"plot_{key}_v2.png") as img:
            assert abs(img.info["dpi"][0] - 300) < 0.01
            img.verify()
    return True


def publish_early(root, r):
    pilot = HOME / "boundary_check_v2/summary.json"
    if pilot.exists():
        r["pilot"] = read(pilot)
    r["pretraining"] = not bool(r["smoke"])
    r["thresholds"] = {
        k: C[k]
        for k in (
            "judge_group_floor",
            "judge_overall_floor",
            "projection_rate",
            "refusal_ceiling",
            "budget_fraction",
        )
    }
    r["legacy_stop"] = read(HERE / "results/archive_ded18c1/stop.json")
    r["judge_uncertainty"] = cluster_audit(r["judge_attempts"])
    files = plots(r)
    write(root / "report.json", r)
    for name_, data in {
        "v2/series": r,
        "metrics_v2": r,
        "ablations_v2": dict(
            judge_comparisons=r["judge_attempts"],
            policy_smoke=r["smoke"],
            development=r["dev"],
        ),
        "stress_test_v2": dict(
            status="test locked",
            pilot=r.get("pilot"),
            scope="independent base calibration only",
        ),
        "qualitative_examples_v2": dict(
            examples=[],
            reason="No completed locked evaluation",
            prior="interim_v2/qualitative_examples.json",
        ),
    }.items():
        f = RESULTS / (name_ + ".json")
        write(f, data)
        files.append(f)
    log = RESULTS / "optimization_log_v2.md"
    lines = ["# Development decisions", r["status"]]
    for x in r["judge_attempts"]:
        lines.append(
            f"## Judge revision {x['revision']} · {name(x)}\n\nPair accuracy {x['pair_accuracy']:.4%}, worst group {min(x['by_group']):.4%}. Ridge {x['ridge']}, residual weight {x['group_residual']}. Passed {x['passed']}."
        )
    for x in r["smoke"]:
        lines.append(
            f"## Smoke {x['revision']}\n\nProjection rate {x['rate']:.3f}. Failed checks {', '.join(x['failed']) or 'none'}."
        )
    for x in r["dev"]:
        lines.append("Development failures " + ", ".join(x["failed"]))
    log.write_text("\n\n".join(lines) + "\n")
    files.append(log)
    doc = HERE / "REPORT.md"
    doc.write_text(report_text(r))
    files.append(doc)
    validate()
    prov = ROOT / "PROVENANCE_v2.md"
    line = f"- [10_LC_NBA](10_LC_NBA/REPORT.md) · {r['status']} · metrics SHA-256 `{sha(RESULTS / 'metrics_v2.json')}`"
    if line not in prov.read_text():
        with prov.open("a") as f:
            print("\n" + line, file=f)
    files.append(prov)
    from realv2.screening import commit

    commit(
        files,
        "results(v2): publish LC-NBA validation and enforce the closed policy gate",
    )


def publish_final(root, r):
    from realv2.publish import publish_report

    write(root / "report.json", r)
    publish_report("10", r)
