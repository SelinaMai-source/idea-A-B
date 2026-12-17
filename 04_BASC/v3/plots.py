"""Reproducible 300-dpi renderings of the balanced seed means."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import HIGH
from .public import BASELINES, BB, COSTS, FULL, MF, NOF, NOH, NOI, VARIANTS, WB
from .runner import ALL, OUT

LABEL = {
    **{m: m for m in ALL},
    WB: "LOLA · oracle",
    BB: "LOLA · black box",
    NOF: "w/o filter",
    NOH: "w/o history",
    NOI: "w/o IC",
}
COLOR = dict(
    zip(
        ALL,
        [
            "#147987",
            "#7f569f",
            "#c88617",
            "#335ba0",
            "#ad4951",
            "#398050",
            "#162a46",
            "#b35d0c",
            "#6d7890",
            "#0b8883",
        ],
        strict=True,
    )
)
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.labelcolor": "#233853",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b9c5d2",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlecolor": "#142944",
        "xtick.color": "#384c64",
        "ytick.color": "#384c64",
        "legend.frameon": False,
        "savefig.dpi": 300,
    }
)


def save(fig, name):
    fig.savefig(
        OUT / f"plot_{name}_v3.png",
        facecolor="white",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.15,
    )
    plt.close(fig)


def decorate(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce3e9", lw=0.6)
    ax.tick_params(length=2)


def line(ax, m, x, y):
    i = ALL.index(m)
    ax.plot(
        x,
        y,
        marker="o^sDPXov<>"[i],
        color=COLOR[m],
        ms=5,
        markeredgecolor="white",
        markeredgewidth=0.45,
        lw=2.4 if m == FULL else 1.4,
        ls="--" if m in [BB, NOI, NOH] else "-",
        label=LABEL[m],
    )


def gap(d):
    fig, axes = plt.subplots(2, 2, figsize=(8.9, 5.9))
    for ax, (k, title, scale) in zip(
        axes.flat,
        [
            ("cumulative", "a    Five-game score (points)", 1),
            ("reward_drop", "b    Score loss, E1 − E5 (points)", 1),
            ("participation", "c    Human work share (%)", 100),
            ("share_drop", "d    Share loss, E1 − E5 (pp)", 100),
        ],
        strict=True,
    ):
        for m in BASELINES:
            line(
                ax,
                m,
                COSTS,
                [scale * d["aggregate"][m][str(c)]["mean"][k] for c in COSTS],
            )
        decorate(ax)
        ax.axvspan(0.6, 1.03, color="#eef2f7", zorder=-5)
        ax.set(title=title, xticks=COSTS, xlim=(-0.035, 1.035))
        if "drop" in k:
            ax.axhline(0, lw=0.8, color="#75869a", zorder=-1)
    fig.subplots_adjust(wspace=0.24, hspace=0.39, top=0.81, bottom=0.12)
    fig.text(
        0.066,
        0.97,
        "Partner adaptation during deployment   /   DEV",
        fontsize=12,
        fontweight="bold",
        color="#162a46",
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.51, 0.95),
        ncol=6,
        columnspacing=1.3,
        handlelength=1.7,
        fontsize=8,
    )
    fig.text(
        0.5,
        0.028,
        "Private cost per work event (points / 20)     ·     Shading marks the two high-cost conditions",
        ha="center",
    )
    save(fig, "gap_diagnosis")


def seed_values(data, m, key, costs=HIGH):
    return np.mean(
        [[v[key] for _, v in sorted(data[m][str(c)]["seeds"].items())] for c in costs],
        axis=0,
    )


def main(data, split):
    fig, axes = plt.subplots(1, 3, figsize=(9.7, 4.45))
    methods = (*BASELINES, FULL)
    for idx, (ax, key, title, factor) in enumerate(
        zip(
            axes,
            ["cumulative", "e5_soups", "participation"],
            ["a    Five-game points", "b    E5 deliveries", "c    Human share (%)"],
            [1, 1, 100],
            strict=True,
        )
    ):
        for i, m in enumerate(methods):
            v = factor * seed_values(data, m, key)
            ax.scatter(
                v,
                i + np.linspace(-0.18, 0.18, len(v)),
                s=10,
                c=COLOR[m],
                alpha=0.3,
                edgecolor="none",
            )
            ax.errorbar(
                v.mean(),
                i,
                xerr=2.776445105 * v.std(ddof=1) / np.sqrt(len(v)),
                fmt="o",
                ms=6,
                color=COLOR[m],
                mec="white",
                mew=0.8,
                lw=1.6,
                capsize=3,
            )
        ax.axhspan(5.55, 6.45, color="#eef2f7", zorder=-5)
        ax.set(
            title=title,
            yticks=range(7),
            yticklabels=[LABEL[m] for m in methods] if not idx else [],
            ylim=(6.52, -0.5),
        )
        decorate(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color="#dce3e9", lw=0.6)
    fig.subplots_adjust(wspace=0.15, top=0.8, bottom=0.16)
    fig.text(
        0.028,
        0.95,
        f"Mixed motives   /   {split.upper()}",
        fontsize=12,
        fontweight="bold",
        color="#162a46",
    )
    fig.text(
        0.03,
        0.025,
        "High costs pooled equally     ·     Faint dots show seeds     ·     Intervals are 95% t intervals for each mean",
        fontsize=9,
    )
    save(fig, "main")


def trajectory(data, split):
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.9), sharey=True)
    for ax, c in zip(axes, HIGH, strict=True):
        episodes = range(1, 6)
        for m in [BB, WB, MF, FULL]:
            line(
                ax,
                m,
                episodes,
                [seed_values(data, m, f"e{i}_reward", [c]).mean() for i in episodes],
            )
        decorate(ax)
        ax.set(xticks=episodes, xlabel="Episode", title=f"Private cost {c:.1f}")
    axes[0].set_ylabel("Sparse points per game")
    fig.subplots_adjust(top=0.73, wspace=0.13, bottom=0.16)
    fig.text(
        0.071,
        0.95,
        f"Score over five games   /   {split.upper()}",
        fontsize=12,
        fontweight="bold",
        color="#162a46",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=4,
        bbox_to_anchor=(0.5, 0.94),
        loc="upper center",
    )
    save(fig, "long_horizon")


def ablation(data, split):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.9))
    for k, ax, title in zip(
        ["cumulative", "e5_soups"],
        axes,
        ["a    Δ five-game points", "b    Δ E5 deliveries"],
        strict=True,
    ):
        for i, m in enumerate(VARIANTS[1:]):
            for j, c in enumerate([0.0, *HIGH]):
                v = seed_values(data, FULL, k, [c]) - seed_values(data, m, k, [c])
                ax.errorbar(
                    v.mean(),
                    i * 4 + j,
                    xerr=2.776445105 * v.std(ddof=1) / np.sqrt(5),
                    fmt="o^s"[j],
                    ms=6,
                    color=COLOR[m],
                    mec="white",
                    mew=0.8,
                    capsize=3,
                    lw=1.6,
                )
        ax.axvline(0, lw=1, color="#47596e")
        ax.set_yticks(
            [4 * i + j for i in range(3) for j in range(3)],
            [
                f"{LABEL[m]}     {c:.1f}" if ax is axes[0] else f"{c:.1f}"
                for m in VARIANTS[1:]
                for c in (0.0, *HIGH)
            ],
        )
        ax.set(title=title, ylim=(10.7, -0.7))
        decorate(ax)
    fig.subplots_adjust(wspace=0.21, top=0.8, bottom=0.14, left=0.2)
    fig.text(
        0.033,
        0.947,
        f"Full policy minus each ablation   /   {split.upper()}",
        fontsize=12,
        fontweight="bold",
        color="#162a46",
    )
    fig.text(
        0.033,
        0.884,
        "Positive differences favor BASC-v3. Each row identifies the omitted component and private cost.",
    )
    fig.text(
        0.033,
        0.025,
        "Means and paired 95% t intervals over five seeds     ·     Intervals are unadjusted for multiplicity",
    )
    save(fig, "ablation")
