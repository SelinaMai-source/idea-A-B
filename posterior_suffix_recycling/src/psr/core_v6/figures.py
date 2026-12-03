"""Static learning curves from frozen development evidence."""

import numpy as np
from matplotlib import pyplot as plt

from .common import OUT, read


def render_learning_curves():
    calibration = read("calibration_cpu.json")
    raw = read("r0_comparison_cpu.json")
    successful = [s for s in raw["seeds"] if s["complete"]]
    if not (calibration["complete"] and successful):
        return
    fig, axes = plt.subplots(
        1, 2, figsize=(10.7, 3.8), layout="constrained", sharey=True
    )
    colors = ("#275dad", "#d95f36", "#18836a", "#845caf", "#82722c")
    configurations = (
        ("continuous_proprio", "Proprio, continuous hidden"),
        ("rolling_proprio", "Proprio, rolling"),
        ("rolling_privileged", "Privileged state, rolling"),
    )
    for (key, label), color in zip(configurations, colors):
        rows = [r for r in calibration["rows"] if r["mode"] == key]
        steps = sorted({r["step"] for r in rows})
        for seed in sorted({r["seed"] for r in rows}):
            rates = [r["mean_success"] for r in rows if r["seed"] == seed]
            axes[0].plot(steps, rates, linewidth=1, alpha=0.25, color=color)
        axes[0].plot(
            steps,
            [
                np.mean([r["mean_success"] for r in rows if r["step"] == s])
                for s in steps
            ],
            marker="o",
            color=color,
            label=label,
        )
    axes[0].set(
        title="Calibration on LIBERO-Goal (three tasks)",
        xlabel="Uniform training updates",
        ylabel="Mean task success",
    )
    axes[0].set_xticks(sorted({r["step"] for r in calibration["rows"]}))
    axes[0].legend(loc="best", frameon=False, fontsize=8)
    curves = (
        ("uniform", "Uniform"),
        ("uniform_ema", "Uniform + EMA"),
        ("aioli_success_adapted", "Aioli-success adapted"),
        ("datamil_group_meta_adapted", "DataMIL group meta adapted"),
        ("finite_update", "Finite-update selector"),
    )
    for (key, label), color in zip(curves, colors):
        lines = [r for s in successful for r in s["methods"] if r["method"] == key]
        if not lines:
            continue
        times = [c["fraction"] * lines[0]["budget_s"] for c in lines[0]["fixed_grid"]]
        values = np.array(
            [[point["success"] for point in r["fixed_grid"]] for r in lines]
        )
        axes[1].plot(
            times,
            values.mean(axis=0),
            marker="o",
            linewidth=1.5,
            label=label,
            color=color,
        )
    axes[1].axhline(
        np.mean(
            [r["common_development_evaluation"]["mean_success"] for r in successful]
        ),
        color="#666666",
        linestyle="--",
        linewidth=1,
        label="Frozen anchor diagnostic",
    )
    axes[1].set(
        title=f"Costed development ({len(successful)} paired training seeds)",
        xlabel="Total algorithm time (s)",
    )
    axes[1].set_xticks(times)
    axes[1].legend(loc="best", frameon=False, fontsize=8)
    for ax in axes:
        ax.set_ylim(-0.035, 1.035)
        ax.grid(axis="y", alpha=0.25, linewidth=0.7)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "r0_learning_curves.png", dpi=175)
    plt.close(fig)
