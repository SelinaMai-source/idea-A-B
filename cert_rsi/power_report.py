"""Render the post-hoc power study from its public summary."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .infer import digest, read
from .power_study import OUT


def figure(d):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.edgecolor": "#c3cfda",
        "axes.titleweight": "bold", "text.color": "#142b44",
        "xtick.color": "#354f68", "ytick.color": "#354f68",
        "axes.labelcolor": "#354f68", "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9))
    fig.subplots_adjust(left=.052, right=.985, top=.765, bottom=.25, wspace=.245)
    fig.text(.022, .917, "How much of a real improvement survives certification?",
             fontsize=16, weight="bold")
    fig.text(.022, .858, "MBPP-calibrated simulation    /    8.91% discordance    /    "
             "0.39% new adverse events    /    640 fresh pairs per ten opportunities",
             fontsize=10, color="#425b73")
    labels = [
        ("E149", "E 149 · 64", "#788797", "v"),
        ("Bonf192", "Bonferroni · 192", "#bd6109", "s"),
        ("eLOND128", "e-LOND · 128", "#59a59a", "^"),
        ("eLOND192", "e-LOND · 192", "#006766", "o"),
        ("SignLOND192", "Fixed sign LOND · 192", "#6949a4", "D"),
    ]
    x = np.arange(3, 9)
    z = [3, 5, 8]
    for i, ax in enumerate(axes):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e9ef")
        ax.tick_params(length=0, pad=5)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_title(["A   First candidate accepted", "B   True edits accepted",
                      "C   At least one true acceptance"][i],
                     loc="left", fontsize=10.5, pad=12)
        ax.set_xlabel("True improvement (percentage points)", labelpad=8)
        ax.set_xticks(x if i == 0 else z)
        ax.set_ylim(-.015, .71 if i == 1 else 1.03)
        ax.set_yticks(np.arange(0, .61 if i == 1 else 1.01, .1 if i == 1 else .2))
        for name, title, color, marker in labels:
            if i == 0:
                y = [d["first"]["positive"][str(p)][name]["pass"] for p in x]
            else:
                key = "true_per_opportunity" if i == 1 else "any_true"
                y = [d["families"][f"positive-{p}"][name][key] for p in z]
            ax.plot(x if i == 0 else z, y, color=color, marker=marker,
                    lw=2 if name == "eLOND192" else 1.5, markersize=5, label=title,
                    linestyle="--" if name in ("E149", "Bonf192") else "-")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=5, frameon=False, bbox_to_anchor=(.5, .077), columnspacing=2.4)
    fig.text(.022, .032, "A conditions on first launch (100,000 trials).  "
             "B and C include the Fit-64 screen, five nulls and five true edits "
             "in random order (30,000 families). Lines connect simulated scenarios.",
             fontsize=8.5, color="#425b73")
    fig.savefig(OUT / "power.png", dpi=300)
    plt.close(fig)


def pct(x):
    return f"{100 * x:.2f}%"


def report(d):
    main = d["first"]["positive"]
    families = d["families"]
    rows = [
        "# Can a shared 640-question budget detect useful edits?",
        "",
        "This CPU simulation uses MBPP paired outcome counts from seed 17. "
        "It estimates sensitivity to assumed effects. No new workflow ran, no transfer "
        "score entered calibration, and no locked result or deployment decision changed.",
        "",
        "![Conditional power and family performance](power.png)",
        "",
        "## First candidate, conditional on reaching certification",
        "",
        "Rates include the risk check except for the original Bonferroni control. "
        "Here the null column is a **single test** under no improvement. "
        "Costs count paired questions, each scored on two workflows.",
        "",
        "| Method | Null | +3 pp | +4 pp | +5 pp | +6 pp | +7 pp | +8 pp | Mean pairs at +5 pp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in main["0"]:
        values = " | ".join(pct(a[name]["pass"]) for a in main.values())
        rows.append(f"| {name} | {values} | {main['5'][name]['mean_pairs']:.1f} |")
    rows += [
        "",
        "## Ten opportunities with a shared pool",
        "",
        "One hypothetical edit arrives each round. The paired bootstrap screen "
        "uses 64 fresh simulated fit observations per opportunity. All arms see "
        "identical opportunities and potential outcome streams. Fixed-size tests "
        "need their full allocation. Sequential tests can spend the final one or "
        "two blocks. Unused blocks remain available. A partial budget cannot fund "
        "a full fixed-size test.",
        "",
        "The all-null column is the chance of **any false acceptance** in ten "
        "rounds. Each mixed family has five null and five beneficial opportunities "
        "in random order. Power divides true acceptances by five, including skipped "
        "and unfunded opportunities. FDR averages the false fraction among deployments "
        "with zero assigned when none occur. The final four columns use +5 pp.",
        "",
        "| Method | All-null any false | Power +3 pp | Power +5 pp | Power +8 pp | Mixed FDR | ≥1 true | Mean true count | Mean pairs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in families["positive-5"].items():
        zero = families["positive-0"][name]
        values = " | ".join(pct(families[f"positive-{p}"][name]["true_per_opportunity"])
                            for p in [3, 5, 8])
        rows.append(
            f"| {name} | {pct(zero['any_false'])} | {values} | {pct(r['fdr'])} "
            f"| {pct(r['any_true'])} | {r['mean_true']:.3f} | {r['mean_pairs']:.1f} |"
        )
    lo, hi = families["positive-0"]["eLOND192"]["any_false_ci"]
    rows += [
        "",
        f"The 95% Wilson interval for all-null e-LOND 192 is {pct(lo)} to {pct(hi)}. "
        f"Removing the fit screen gives {pct(families['unscreened-null']['eLOND192']['any_false'])}. "
        f"At the risk boundary (10% new adverse probability, +8 pp efficacy), "
        f"the chance of any e-LOND 192 deployment is {pct(families['unsafe-boundary']['eLOND192']['any_false'])}. "
        "The original Bonferroni rule does not test risk.",
        "",
        "## Sensitivity to disagreements and adverse outcomes",
        "",
        "First e-LOND test with at most 192 questions. Only the simulation "
        "parameters vary across rows.",
        "",
        "| Calibration | Discordance | New adverse | Null | +3 pp | +5 pp | +8 pp |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, profile in d["profiles"].items():
        values = " | ".join(pct(d["first"][label][str(p)]["eLOND192"]["pass"])
                            for p in [0, 3, 5, 8])
        rows.append(f"| {label} | {pct(profile['d'])} | {pct(profile['risk'])} | {values} |")
    rows += [
        "",
        "## What changes the result",
        "",
        "The +5 pp effect is a hypothetical increase in correctness probability. "
        "The positive-fit subset actually averaged +1.09 pp on certification. "
        "The first e-LOND test at +5 pp has much higher power than the old 64-pair "
        "gate. Most of this advantage disappears against larger fixed-sample controls. "
        "At the same 640-pair ceiling, fixed sign LOND 192 finds more moderate "
        "improvements. With +8 pp, early stopping frees enough pairs for more "
        "true acceptances under sequential testing. There is no uniform winner.",
        "",
        "A future independent pilot should measure disagreements and new adverse outcomes "
        "on development tasks before choosing a cap. Retain a fixed sign comparator with "
        "the same allocation schedule. These simulations do not establish an effect "
        "on MATH or justify changing the completed seed-17 gate.",
        "",
        "See the [design and assumptions](../../../POWER.md) and "
        "[counts, rates, simulation errors and paired-question costs](metrics.json).",
    ]
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    data = read(OUT / "metrics.json")
    if digest({k: v for k, v in data.items() if k != "fingerprint"}) != data["fingerprint"]:
        raise ValueError("simulation output changed")
    figure(data)
    (OUT / "REPORT.md").write_text(report(data))
