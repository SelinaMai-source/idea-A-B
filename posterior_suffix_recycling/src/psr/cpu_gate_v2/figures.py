"""Scientific plots from the persisted CPU gate tables."""

from collections import defaultdict
from statistics import mean
import numpy as np

from psr.cpu_gate.common import TERMINAL
from psr.utils import ROOT

from .experiment import csv_rows
from .runner import E, F, G, OUT


REPORT = ROOT / "reports/cpu_gate_v2"
FIGURES = REPORT / "figures"
COLORS = {
    TERMINAL: "#20262e",
    "global_0.15": "#8b929f",
    "global_1": "#2c7d93",
    "guide_full": "#8058a5",
    "action_1": "#7c8c37",
    "shared_full": "#147c64",
    "shared_rank8": "#447da1",
    "prior_pool_M8": "#b33563",
    "fpo_adapted": "#bf621e",
    "dppo_adapted": "#67676b",
    "reinflow_adapted": "#b98714",
    G: "#2478bf",
    "ef": "#994c2c",
    "gf": "#4d60b7",
}
SHORT = {
    TERMINAL: "Terminal",
    "global_0.15": "Original PSR",
    "global_1": "Global 1",
    "action_1": "Action 1",
    "guide_full": "Full guide",
    "dppo_adapted": "DPPO",
    "reinflow_adapted": "ReinFlow",
    "fpo_adapted": "FPO",
    G: "Effect M1",
    "shared_full": "Shared full",
    "shared_diag": "Shared diagonal",
    "shared_rank4": "Shared R4",
    "shared_rank8": "Shared R8",
    "prior_pool_M4": "Pool M4",
    "prior_pool_M8": "Pool M8",
    "ef": "EF",
    "gf": "GF",
}


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=170, bbox_inches="tight")


def decorate(ax, x, y, title):
    ax.set(xlabel=x, ylabel=y, title=title)
    ax.grid(alpha=0.22, color="#677788", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def curves_plot(plt, curves, task, field, run_stage, name, lock):
    groups = defaultdict(lambda: defaultdict(list))
    for r in curves:
        if (
            r["task"] == task
            and r["stage"] == run_stage
            and r["protocol"] == "A"
            and r["status"] == "COMPLETE"
        ):
            groups[r["method"]][r["seed"]].append(r)
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
    by_time = run_stage == "time"
    axis = "training_seconds" if by_time else "step"
    sign = -1 if field == "reward" else 1
    ylabel = {
        "reward": "Regret ↓",
        "discounted_return": "Discounted return ↑",
        "success": "Success rate ↑",
    }[field]
    for method, seeds in groups.items():
        end = min(max(p[axis] for p in values) for values in seeds.values())
        if by_time:
            end = min(end, lock["time_budget_seconds"][task])
        xx = (
            np.linspace(0, end, 65)
            if by_time
            else sorted({p[axis] for values in seeds.values() for p in values})
        )
        ys = []
        for values in seeds.values():
            ordered = sorted(values, key=lambda v: v[axis])
            ys.append(
                sign
                * np.interp(xx, [p[axis] for p in ordered], [p[field] for p in ordered])
            )
        y = np.stack(ys)
        color = COLORS.get(method)
        ax.plot(xx, y.mean(0), label=SHORT.get(method, method), color=color, lw=1.7)
        if len(y) > 1:
            band = 1.96 * y.std(0, ddof=1) / np.sqrt(len(y))
            ax.fill_between(
                xx, y.mean(0) - band, y.mean(0) + band, color=color, alpha=0.09
            )
    xlabel = (
        "Training seconds"
        if by_time
        else "Context queries"
        if task == "T1"
        else "Primitive steps"
    )
    decorate(
        ax,
        xlabel,
        ylabel,
        f"{task} · Protocol A · {'equal training time' if by_time else 'equal interactions'}",
    )
    ax.legend(fontsize=8, ncol=3, frameon=False)
    save(fig, name)
    plt.close(fig)


def mechanisms(plt):
    if not (OUT / "component_screen.csv").exists():
        return
    data = csv_rows("component_screen.csv")
    block = [
        r for r in data if r["task"] == "T1" and r["case"] == "bc" and r["K"] == "2"
    ]
    block = [
        r
        for r in block
        if r["method"]
        in {TERMINAL, "global_0.15", "global_1", "guide_full", "action_1", G, *E, *F}
    ]
    fig, ax = plt.subplots(figsize=(9.2, 4.8), layout="constrained")
    base = next(
        float(r["gradient_trace_cov"]) for r in block if r["method"] == TERMINAL
    )
    label_offsets = {
        TERMINAL: (5, 10),
        G: (6, 4),
        "global_0.15": (5, -13),
        "global_1": (-13, -16),
        "action_1": (7, 9),
        "prior_pool_M4": (7, -17),
        "shared_full": (7, 15),
        "shared_rank4": (6, -21),
        "shared_rank8": (6, -8),
        "shared_diag": (5, 11),
    }
    for r in block:
        m = r["method"]
        x, y = float(r["total_probe_seconds"]), float(r["gradient_trace_cov"]) / base
        ax.scatter(x, y, color=COLORS.get(m, "#708694"), s=40)
        ax.annotate(
            SHORT.get(m, m),
            (x, y),
            xytext=label_offsets.get(m, (5, 4)),
            textcoords="offset points",
            fontsize=8,
        )
    ax.margins(x=0.16, y=0.15)
    decorate(
        ax,
        "Mechanism probe time (s)",
        "Gradient trace covariance / Terminal",
        "T1 BC · 1,024 paired draws",
    )
    save(fig, "06_component_cost")
    plt.close(fig)

    guide = [r for r in block if r["method"] in ["guide_full", *E]]
    fig, ax = plt.subplots(figsize=(8.2, 4.6), layout="constrained")
    components = [
        ("calibration_seconds", "Calibration draws"),
        ("jacobian_seconds", "Calibration Jacobians"),
        ("factorization_seconds", "Factorization"),
        ("mean_vjp_seconds", "Mean VJP"),
    ]
    names = [SHORT[r["method"]] for r in guide]
    bottom = np.zeros(len(guide))
    for key, label in components:
        value = np.array([float(r.get(key) or 0) for r in guide])
        ax.bar(names, value, bottom=bottom, label=label)
        bottom += value
    total = np.array([float(r["guide_seconds"]) for r in guide])
    ax.bar(
        names,
        np.maximum(0, total - bottom),
        bottom=bottom,
        label="Other / full routine",
        color="#78869b",
    )
    decorate(
        ax, "Guide", "Seconds per 1,024 draws", "Guide construction breakdown · T1 BC"
    )
    ax.legend(fontsize=8, frameon=False)
    save(fig, "07_guide_breakdown")
    plt.close(fig)
    pool = csv_rows("candidate_pool_diagnostics.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4), layout="constrained", sharey=True)
    for ax, m in zip(axs, ("4", "8")):
        for c in sorted({float(r["coupling"]) for r in pool}):
            g = sorted(
                (r for r in pool if r["M"] == m and float(r["coupling"]) == c),
                key=lambda r: int(r["dimension"]),
            )
            ax.plot(
                [int(r["dimension"]) for r in g],
                [float(r["anchor_weight"]) for r in g],
                marker="o",
                label=f"Coupling {c:g}",
            )
        decorate(ax, "Innovation dimension", "Mean anchor weight", f"Prior pool M={m}")
        ax.set_ylim(0, 1.04)
    axs[1].legend(frameon=False, fontsize=8)
    save(fig, "08_pool_concentration")
    plt.close(fig)

    analytic = csv_rows("nuisance_clipping.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4), layout="constrained", sharey=True)
    for ax, field in zip(axs, ("extra_clip", "missing_clip")):
        for scenario in ("nuisance_only", "behavior_only", "both"):
            arr = [
                r
                for r in analytic
                if r["method"] == TERMINAL and r["scenario"] == scenario
            ]
            ax.plot(
                [float(r["joint_kl"]) for r in arr],
                [float(r[field]) for r in arr],
                marker="o",
                label=scenario.replace("_", " "),
            )
        decorate(
            ax,
            "Joint KL",
            "Paired fraction",
            "Extra clipping" if field == "extra_clip" else "Missing clipping",
        )
    axs[0].legend(frameon=False, fontsize=8)
    save(fig, "09_nuisance_clipping")
    plt.close(fig)


def horizons(plt, rows):
    mechanism = (
        csv_rows("component_screen.csv")
        if (OUT / "component_screen.csv").exists()
        else []
    )
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 4), layout="constrained")
    for task, ax in zip(("T1", "T2"), axs[:2]):
        by = defaultdict(list)
        for row in rows:
            if (
                row["stage"] == "hk"
                and row["task"] == task
                and row["status"] == "COMPLETE"
            ):
                by[row["method"], row["K"]].append(row["primary_auc"])
        for method in sorted({m for m, k in by}):
            ks = sorted(k for m, k in by if m == method)
            ax.plot(
                ks,
                [mean(by[method, k]) for k in ks],
                marker="o",
                label=SHORT.get(method, method),
                color=COLORS.get(method),
            )
        decorate(
            ax,
            "Executed K (H=4)",
            "Regret-AUC ↓" if task == "T1" else "Return-AUC ↑",
            f"{task} learning",
        )
        ax.set_xticks([1, 2, 4])
        if by:
            ax.legend(fontsize=7, frameon=False)
    ax = axs[2]
    ref = {
        int(r["K"]): float(r["gradient_trace_cov"])
        for r in mechanism
        if r["task"] == "T1" and r["case"] == "bc" and r["method"] == TERMINAL
    }
    for method in ["global_1", "guide_full", G]:
        block = sorted(
            (
                r
                for r in mechanism
                if r["task"] == "T1" and r["case"] == "bc" and r["method"] == method
            ),
            key=lambda r: int(r["K"]),
        )
        ks = [int(r["K"]) for r in block]
        ax.plot(
            ks,
            [1 - float(r["gradient_trace_cov"]) / ref[k] for k, r in zip(ks, block)],
            marker="o",
            label=SHORT[method],
            color=COLORS.get(method),
        )
    decorate(ax, "Executed K (H=4)", "Fractional variance reduction", "T1 BC mechanism")
    ax.set_xticks([1, 2, 4])
    if mechanism:
        ax.legend(fontsize=7, frameon=False)
    save(fig, "10_horizon")
    plt.close(fig)


def differences(plt, pairs):
    selected = [
        r
        for r in pairs
        if r["stage"] == "confirm"
        and r["protocol"] == "A"
        and r["family"] == "primary"
        and r["ci95"]
    ]
    if not selected:
        return
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(
            13,
            max(
                4,
                0.27
                * max(sum(r["task"] == task for r in selected) for task in ("T1", "T2"))
                + 2,
            ),
        ),
        layout="constrained",
    )
    for task, ax in zip(("T1", "T2"), axs):
        rows = [r for r in selected if r["task"] == task]
        for i, r in enumerate(rows):
            lower, upper = r["ci95"]
            ax.errorbar(
                r["mean"],
                i,
                xerr=[[r["mean"] - lower], [upper - r["mean"]]],
                marker="o",
                ms=4,
                color=COLORS.get(r["candidate"], "#476592"),
                capsize=3,
            )
        ax.set_yticks(
            range(len(rows)),
            [
                f"{SHORT.get(r['candidate'],r['candidate'])} vs {SHORT.get(r['baseline'],r['baseline'])}"
                for r in rows
            ],
            fontsize=8,
        )
        ax.invert_yaxis()
        ax.axvline(0, color="#888888", lw=1)
        decorate(ax, "Paired AUC improvement · 95% CI", "", task)
    save(fig, "11_paired_differences")
    plt.close(fig)


def execute(rows, curves, pairs, lock):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "axes.labelsize": 10, "axes.titlesize": 12}
    )
    for task, field, stage, name in [
        ("T1", "reward", "confirm", "01_t1_regret"),
        ("T2", "discounted_return", "confirm", "02_t2_return"),
        ("T2", "success", "confirm", "03_t2_success"),
        ("T1", "reward", "time", "04_t1_time"),
        ("T2", "discounted_return", "time", "05_t2_time"),
    ]:
        curves_plot(plt, curves, task, field, stage, name, lock)
    mechanisms(plt)
    horizons(plt, rows)
    differences(plt, pairs)
