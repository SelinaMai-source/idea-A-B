"""Figures for measured diagnostics only. No synthetic v1 panels."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from .reports import EVIDENCE, load, diagnose
from .long import TARGETS, ROOT
from .cifar import ORDER

plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "font.size": 10,
        "axes.edgecolor": "#cbd5e1",
        "text.color": "#153345",
        "axes.labelcolor": "#153345",
        "ytick.color": "#153345",
        "xtick.color": "#153345",
    }
)
blue, teal, muted, orange = "#174860", "#008278", "#697789", "#ad5311"


def finish(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def plot():
    items = [
        (m, diagnose(load(EVIDENCE / f"long_{m}.json")))
        for m in TARGETS
        if (EVIDENCE / f"long_{m}.json").exists()
    ]
    fig, ax = plt.subplots(figsize=(7.4, 2.7 + 0.38 * len(items)))
    for j, (m, rows) in enumerate(items):
        y = len(items) - 1 - j
        ax.hlines(y, 0, 1, color="#e4eaf0", lw=1)
        for i, (name, n, value, *_) in enumerate(rows):
            ax.scatter(
                value,
                y + 0.18 * (1 - i),
                s=53,
                marker=["o", "s", "^"][i],
                color=[teal, blue, orange][i],
                label=(["Current", "Release", "All rows"][i] + f" (n={n})")
                if not j
                else None,
            )
            left = 0 < TARGETS[m] - value < 0.043
            ax.text(
                value + (-0.009 if left else 0.009),
                y + 0.18 * (1 - i),
                f"{value:.3f}",
                ha="right" if left else "left",
                va="center",
                fontsize=8,
            )
        ax.vlines(
            TARGETS[m],
            y - 0.32,
            y + 0.32,
            linestyle="dashed",
            color=muted,
            zorder=0,
            label="Paper" if not j else None,
        )
    ax.set_yticks(
        range(len(items)),
        [m.upper() if m == "bm25" else m.title() for m, _ in items[::-1]],
    )
    ax.set(
        xlim=(0.46, 0.90),
        ylim=(-0.6, len(items) - 0.4),
        xlabel="Recall@5   ·   all required sessions",
    )
    ax.set_title(
        "LongMemEval M   /   The same rankings under three inclusion rules",
        loc="left",
        weight="bold",
        pad=35,
    )
    ax.legend(
        ncol=4,
        fontsize=8,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.01),
        frameon=False,
    )
    finish(fig, ROOT / "06_WHI_MEM/results/plot_retrieval_audit_v1.png")
    log = load(EVIDENCE / "reflexion_log_audit.json")
    fig, ax = plt.subplots(figsize=(7.1, 3.2))
    x = [r["trial"] + 1 for r in log]
    y = [r["solved"] for r in log]
    ax.plot(x[:12], y[:12], "-o", color=teal, lw=2, ms=4)
    ax.plot(x[11:], y[11:], "--o", color=muted, ms=4)
    ax.annotate(
        f"{y[11]} / 134 at trial 12",
        xy=(12, y[11]),
        xytext=(8, 107),
        arrowprops={"arrowstyle": "->", "color": blue},
    )
    ax.set_xticks(x)
    ax.set(xlabel="Trial", ylabel="Cumulative solved tasks", ylim=(75, 138))
    ax.grid(axis="y", alpha=0.25)
    ax.set_title(
        "ALFWorld   /   Reflexion author logs, no new inference",
        loc="left",
        weight="bold",
        pad=12,
    )
    finish(fig, ROOT / "08_DR_CR/results/plot_log_audit_v1.png")
    evidence = EVIDENCE / "lola.json"
    if evidence.exists():
        results = load(evidence)
        values = [(r["ret1"] + r["ret2"]) / 2 for r in results["rows"]]
        fig, ax = plt.subplots(figsize=(7.1, 3))
        ax.axhspan(
            results["target"] - results["spread"],
            results["target"] + results["spread"],
            color=teal,
            alpha=0.12,
            label="Paper mean ± SD",
        )
        ax.axhline(results["target"], linestyle="--", color=teal, lw=1)
        ax.scatter(np.arange(1, 51), values, c=blue, s=13)
        ax.axhline(
            results["mean"],
            color=orange,
            lw=1,
            label=f"Local mean {results['mean']:.3f}",
        )
        ax.set(xlabel="Independent initialization", ylabel="Final normalized return")
        ax.legend(frameon=False, loc="lower right")
        ax.set_title(
            "LOLA-Ex   /   Iterated Prisoner’s Dilemma",
            loc="left",
            weight="bold",
            pad=12,
        )
        finish(fig, ROOT / "04_BASC/results/plot_lola_reproduction_v1.png")

    checks = load(EVIDENCE / "checks.json")
    mm = checks["02"]
    fig, ax = plt.subplots(figsize=(6.9, 3.1))
    labels = ["Episode", "Start time", "End time", "Question type", "Answer"]
    ix = np.arange(len(labels))
    for offset, group, color, caption in [
        (
            -0.18,
            [mm["representation_alignment"]] * len(labels),
            teal,
            "Multimodal representation",
        ),
        (
            0.18,
            [mm["raw_matches"][field] for field in mm["fields"]],
            blue,
            "Raw inference",
        ),
    ]:
        bars = ax.barh(ix + offset, group, height=0.32, color=color, label=caption)
        ax.bar_label(bars, padding=3, fontsize=8)
    ax.set_yticks(ix, labels)
    ax.set_xlim(0, 660)
    ax.invert_yaxis()
    ax.set_xlabel("Matching fields in the same row (600 questions)")
    ax.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False, fontsize=9
    )
    ax.set_title(
        "MMToM-QA   /   Alignment of released files", weight="bold", loc="left", pad=30
    )
    finish(fig, ROOT / "02_CS_BToM/results/plot_alignment_audit_v1.png")
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    checksums = checks["07"]
    bars = ax.barh(
        ["Training", "Validation, seen", "Validation, unseen"],
        [checksums["split"][g] for g in ["train", "valid_seen", "valid_unseen"]],
        color=[blue, teal, teal],
        height=0.5,
    )
    ax.bar_label(
        bars, padding=4, labels=[f"{bar.get_width():,}" for bar in bars], fontsize=9
    )
    ax.set_xlim(0, 56000)
    ax.invert_yaxis()
    ax.set_xlabel("Human question and answer pairs")
    ax.set_title(
        "DialFRED   /   Official partition sizes", weight="bold", loc="left", pad=10
    )
    finish(fig, ROOT / "07_AW_EVOI/results/plot_split_audit_v1.png")
    prism = checks["10"]
    counts = np.array(
        [
            int(k)
            for k, v in prism["user_response_count_histogram"].items()
            for _ in range(v)
        ]
    )
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    ax.hist(
        counts,
        bins=np.arange(0, max(counts) + 6, 5),
        color=blue,
        edgecolor="white",
        linewidth=0.7,
    )
    ax.axvline(
        np.median(counts), lw=1.5, color=orange, label=f"Median {np.median(counts):g}"
    )
    ax.legend(frameon=False)
    ax.set_xlabel("Scored responses per participant")
    ax.set_ylabel("Participants")
    ax.set_title(
        f"PRISM   /   Feedback volume across {len(counts):,} participants",
        weight="bold",
        loc="left",
        pad=10,
    )
    finish(fig, ROOT / "10_LC_NBA/results/plot_feedback_audit_v1.png")

    if (EVIDENCE / "cifar_cotta.json").exists():
        fig, ax = plt.subplots(figsize=(8, 4.4))
        for key, name, color in [
            ("source", "Source", muted),
            ("tent_continual", "Continual Tent", blue),
            ("cotta", "CoTTA", teal),
        ]:
            file = EVIDENCE / f"cifar_{key}.json"
            if not file.exists():
                continue
            test = load(file)
            values = np.array(
                [
                    [r["error_pct"] for r in run["rows"] if r["severity"] == 5]
                    for run in test["runs"]
                ]
            )
            err = values.std(0, ddof=1) if len(values) > 1 else None
            ax.errorbar(
                np.arange(len(ORDER)),
                values.mean(0),
                yerr=err,
                label=name + "  " + f"{test['mean']:.2f}%",
                color=color,
                lw=1.6,
                marker="o",
                markersize=4,
                capsize=3,
            )
        ax.set_xticks(
            np.arange(len(ORDER)),
            [name.replace("_", " ").capitalize() for name in ORDER],
            rotation=45,
            ha="right",
            fontsize=8,
        )
        ax.set(
            ylabel="Classification error (%)", xlabel="Corruption order at severity 5"
        )
        ax.set_ylim(bottom=0)
        ax.set_title(
            "CIFAR-10-C   /   Continual adaptation", loc="left", weight="bold", pad=36
        )
        ax.grid(axis="y", alpha=0.2)
        ax.legend(
            ncol=3,
            frameon=False,
            fontsize=9,
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.01),
        )
        finish(fig, ROOT / "09_DE_TTA/results/plot_cifar_reproduction_v1.png")


if __name__ == "__main__":
    plot()
