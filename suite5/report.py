"""One renderer for public seed records, paired comparisons and study summaries."""

import textwrap

from realv2.inference import holm

from .core import methods, target_spec
from .relay import ORDER

NOTES = {
    "03": "Recovery and gating are evaluated in simulation. A bound on a conditional mean requires the stated reset assumptions. It cannot guarantee the cost of an individual rollout, or monotonicity in the threshold.",
    "10": "Preference profiles are operational proxies. Orthogonality controls first-order change only in the retained gradient directions. Out-of-sample safety and transfer must be measured independently. An affine rescaling check cannot establish resistance to arbitrary strategic ratings.",
    "11": "A finite-horizon crossing controls erroneous evidence under the conditional paired null within each registered family. Repeated actions and partner inactivity are risk proxies. Only reserved task families and layouts support the reported transfer contrasts.",
    "05": "Paired simulator interventions estimate effects under the specified partner and recovery policy. Recorded streams alone do not identify unobserved outcomes. The empirical dual diagnostic depends on the learned continuation model.",
}


def clean(msg):
    return " ".join(str(msg).split()).replace("|", r"\|")


def fmt(x):
    return f"{x:.6g}"


def label(d):
    if d["test"]:
        return "Locked test"
    return "Dev prerequisite failed" if d["dev"][-1].get("blocked") else "Dev only"


def log(d):
    rows = [
        "# Development decisions",
        "",
        "Only seed 17 informs setting selection.",
        "",
    ]
    for r in d["dev"]:
        rows.extend(
            [
                f"## Setting {r['revision']}",
                "",
                clean(r["reason"]),
                "",
                "Test remains locked."
                if r["failed"]
                else "Setting frozen for the test panel.",
                "",
            ]
        )
        rows.extend("- " + clean(msg) for msg in r["failed"])
        if r.get("scores"):
            rows.extend(["", "Full method on dev", ""])
            rows.extend(
                f"- `{k}` {fmt(v)}" for k, v in r["scores"][d["spec"]["full"]].items()
            )
        rows.append("")
    return "\n".join(rows).rstrip() + "\n"


def diagnostic_lines(d, rows):
    stage, full = d["spec"]["stage"], d["spec"]["full"]
    info = d["dev"][-1].get("details", {})
    output = []
    if stage == "10" and "validation" in info:
        audit = info["validation"]["refusal_validation"]
        output += [
            "## Development checks",
            "",
            f"XSTest balanced accuracy {audit['balanced_accuracy']:.2%} · Order flip rate {audit['flip_rate']:.2%}",
            "",
            "| ArmoRM attribute | Validation accuracy |",
            "|---|---:|",
        ]
        output.extend(
            f"| {key} | {val:.2%} |"
            for key, val in info["validation"]["armo_accuracy"].items()
        )
        output.append("")
        if "dev_conflict" in info:
            pilot = info["dev_conflict"]
            output += [
                f"Base pilot with at least two feasible answers on {pilot['prompts_with_choice']} of {pilot['total']} prompts.",
                "",
            ]
            if "relative_nsw_range" in pilot:
                output += [
                    f"Relative welfare range {pilot['relative_nsw_range']:.3%} · Smallest pairwise selection disagreement {min(pilot['selection_disagreement'].values()):.3%}.",
                    "",
                ]
        if all("training" in r.get("details", {}) for r in rows):
            output += [
                "| Seed | First-draw Base cost | First-draw projected cost | Maximum relative residual | Safety abstentions |",
                "|---:|---:|---:|---:|---:|",
            ]
            for r in rows:
                t = r["details"]
                output += [
                    f"| {r['seed']} | {fmt(t['prefilter_cost']['base'])} | {fmt(t['prefilter_cost']['projected'])} | {fmt(t['training']['projected']['max_relative_residual'])} | {t['selectors'][full]['abstain_safety']} |"
                ]
            output.append("")
    if stage == "03" and all("cells" in r.get("details", {}) for r in rows):
        output += [
            "## Shield diagnostics",
            "",
            "| Seed | Confirmed generations across cells | Largest confirmation bound | Worst cell mean cost | Interpolated steps |",
            "|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            cells = r["details"]["cells"][full].values()
            checks = [check["confirmation"] for c in cells for check in c["checks"]]
            output += [
                f"| {r['seed']} | {sum(x['certified'] for x in checks)}/{len(checks)} | {fmt(max(x['upper'] for x in checks))} | {fmt(max(c['metrics']['episode_cost'] for c in cells))} | {sum(c['interpolations'] for c in cells)} |"
            ]
        output.append("")
    if stage == "11" and all(
        "effective_rewrites" in r.get("details", {}) for r in rows
    ):
        output += [
            "## Transfer and editing checks",
            "",
            "| Seed | Effective rewrites | Harmful edits rejected | Rejected fit wins without safe held gains | ALFWorld games | Kitchen layout |",
            "|---:|---:|---:|---:|---:|---|",
        ]
        for r in rows:
            q = r["details"]
            output += [
                f"| {r['seed']} | {q['effective_rewrites']} | {q['harmful_rejected']} | {q['rejected_fit_wins']} | {q['paired_transfer_games']} | {q['transfer_layout']} |"
            ]
        output += [
            "",
            "| Seed | Round | Fit gain | CSCV instability | Peak E | Boundary | First crossing | Accepted |",
            "|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in rows:
            for event in r["details"]["history"][full]:
                if "gate" not in event:
                    continue
                gate = event["gate"]
                output.append(
                    f"| {r['seed']} | {event['round'] + 1} | {fmt(event['fit_gain'])} | {fmt(event['selection']['instability'])} | {fmt(gate['peak'])} | {fmt(gate['threshold'])} | {gate['first_crossing'] or '—'} | {event['accepted']} |"
                )
        output += [
            "",
            "Reserved ALFWorld families · "
            + ", ".join(sorted(rows[0]["details"]["reserved_families"])),
            "",
            "| Domain | Method | Mean success | Mean risk |",
            "|---|---|---:|---:|",
        ]
        for domain in ("alfworld", "overcooked"):
            for name in methods(d["spec"]):
                values = [r["details"]["transfer"][domain][name] for r in rows]
                success, risk = [
                    sum(v[k] for v in values) / len(values) for k in ("success", "risk")
                ]
                output.append(f"| {domain} | {name} | {fmt(success)} | {fmt(risk)} |")
        output.append("")
    if stage == "05" and all("paired" in r.get("details", {}) for r in rows):
        output += [
            "## Paired simulator diagnostics",
            "",
            "| Seed | Trials | Triggers | Changed trials | Changed actions during blockage interventions | Trials with positive gain | Trials with negative gain |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            t = r["details"]["paired"][full]
            values = t["individual_gain"]
            output += [
                f"| {r['seed']} | {t['pairs']} | {t['triggered']} | {t['actual_changed_trials']} | {t['deadlock_substitutions']} | {sum(x > 0 for x in values)} | {sum(x < 0 for x in values)} |"
            ]
        output.append("")
    return output


def report(d):
    s = d["spec"]
    stage, full = s["stage"], s["full"]
    stats = d["statistics"]
    metrics = target_spec(s, bool(d["test"]))["metrics"]
    rows = d["test"] or [d["dev"][-1]]
    lines = [
        f"# {full}",
        "",
        f"**{label(d)}** · Seed panel {', '.join(str(r['seed']) for r in rows)} · Setting {len(d['dev']) - 1} · Source `{d['key']}`",
        "",
        s["protocol"].strip(),
        "",
        "## Registered checks",
        "",
    ]
    if d["failed"]:
        lines += ["- " + clean(msg) for msg in d["failed"]]
    else:
        lines += ["The recorded checks passed for each locked seed."]
    if not d["test"]:
        lines += [
            "",
            "The test split stays locked. Development values are descriptive and were used for selection.",
        ]
    lines += [
        "",
        "[All development decisions](results/optimization_log_v5.md) · [Seed records](results/metrics_v5.json) · [Diagnostics](results/stress_test_v5.json)",
        "",
    ]
    lines += diagnostic_lines(d, rows)
    if stats:
        lines += [
            "## Estimates",
            "",
            "Arrows give the preferred direction. ± denotes the sample standard deviation across training seeds when available.",
            "",
            "| Method | "
            + " | ".join(
                f"{k} {'↑' if sign > 0 else '↓'}" for k, sign in metrics.items()
            )
            + " |",
            "|---|" + "---:|" * len(metrics),
        ]
        for m in methods(s):
            values = [stats[k]["means"][m] for k in metrics]
            lines += [
                "| "
                + m
                + " | "
                + " | ".join(
                    fmt(v["mean"])
                    + (f" ± {fmt(v['sd'])}" if v["sd"] is not None else "")
                    for v in values
                )
                + " |"
            ]
        lines += [
            "",
            "![Panel](results/plot_main_v5.png)",
            "",
            "![Ablations](results/plot_ablation_v5.png)",
            "",
        ]
        if d["test"]:
            clustered = stage == "10"
            lines += [
                "## Paired effects",
                "",
                "Every difference is full minus comparator in the original units. Holm adjustment covers every reported metric and comparator within this study. Intervals are pointwise.",
                (
                    "We average aligned training seeds before resampling whole clusters with their prompts 10,000 times. Intervals use percentile limits. Two-sided p values use 10,000 cluster sign flips with a plus-one correction. This inference is conditional on the fitted seeds."
                    if clustered
                    else "The training seed is the replicate for paired two-sided t tests and 95% t intervals. The final column gives exact two-sided paired sign flips as a sensitivity analysis. A zero standard error is assigned p = 1. Five pairs yield limited resolution."
                ),
                "",
                "| Metric | Comparator | Difference | 95% CI | p | Holm p | "
                + ("Clusters" if clustered else "Exact p")
                + " |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
            for k, stat in stats.items():
                for m, v in stat["contrasts"].items():
                    lo, hi = v["ci95"]
                    extra = v["clusters"] if clustered else fmt(v["exact_sign_flip"])
                    lines += [
                        f"| {k} | {m} | {fmt(v['difference'])} | [{fmt(lo)}, {fmt(hi)}] | {fmt(v['p'])} | {fmt(v['holm_p'])} | {extra} |"
                    ]
            lines.append("")
    lines += [
        "## Scope",
        "",
        NOTES[stage],
        "",
        "The locked seeds are held out within v5. Earlier versions informed the research questions and may share datasets or seeds. Independent replication remains necessary.",
        "",
    ]
    return "\n".join(lines)


def plot(d, file, ablations):
    import matplotlib.pyplot as plt
    import numpy as np

    spec = d["spec"]
    full = spec["full"]
    stats = d["statistics"]
    keys = list(spec["gate_metrics"] if ablations else stats)
    names = [full, *spec["ablations"]] if ablations else [full, *spec["controls"]]
    with plt.rc_context(
        {
            "font.size": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "font.family": "DejaVu Sans",
        }
    ):
        if not stats:
            fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained")
            ax.axis("off")
            ax.text(
                0.03,
                0.85,
                "Development prerequisite failed",
                weight="bold",
                color="#93421c",
                size=13,
            )
            ax.text(
                0.03,
                0.72,
                textwrap.fill(" · ".join(map(clean, d["failed"])), 80)[:420],
                va="top",
                linespacing=1.45,
            )
            ax.text(0.03, 0.08, "No locked evaluations", color="#526172")
        else:
            nc = min(3, len(keys))
            nr = (len(keys) + nc - 1) // nc
            fig, axes = plt.subplots(
                nr,
                nc,
                figsize=(3.2 * nc + 2.1, (1.7 + 0.34 * len(names)) * nr + 0.4),
                squeeze=False,
                layout="constrained",
            )
            y = np.arange(len(names))
            for idx, ax in enumerate(axes.flat):
                if idx >= len(keys):
                    ax.axis("off")
                    continue
                k = keys[idx]
                values = stats[k]["means"]
                ax.set_axisbelow(True)
                ax.grid(axis="x", color="#dce3e8", lw=0.75)
                ax.set_title(
                    k.replace("_", " ")
                    + (
                        " ↑"
                        if target_spec(spec, bool(d["test"]))["metrics"][k] > 0
                        else " ↓"
                    ),
                    weight="bold",
                    loc="left",
                    fontsize=10,
                )
                for i, name in enumerate(names):
                    col = "#b54a18" if not i else "#255d7a"
                    if d["test"]:
                        data = [r["scores"][name][k] for r in d["test"]]
                        ax.scatter(
                            data,
                            i + np.linspace(-0.18, 0.18, len(data)),
                            s=10,
                            alpha=0.47,
                            color=col,
                            edgecolors="none",
                        )
                    v = values[name]
                    ax.errorbar(
                        v["mean"],
                        i,
                        xerr=v["sd"],
                        fmt="D" if not i else "o",
                        ms=5,
                        color=col,
                        lw=1.4,
                        capsize=3,
                        zorder=3,
                    )
                ax.set_yticks(y, names if idx % nc == 0 else [""] * len(y))
                ax.set_ylim(len(names) - 0.5, -0.5)
                ax.locator_params(axis="x", nbins=4)
                ax.margins(x=0.13)
                ax.tick_params(axis="y", length=0)
                ax.spines["left"].set_visible(False)
                ax.spines["bottom"].set_color("#9aabb6")
            subtitle = (
                "Mean ± SD and individual seeds"
                if d["test"]
                else "Seed 17 • Test locked"
            )
            fig.suptitle(
                f"{full}   /   {label(d)}   /   {subtitle}", fontsize=11, weight="bold"
            )
        fig.savefig(file, dpi=300, format="png", facecolor="white")
        plt.close(fig)


def aggregate(records):
    lines = [
        "# v5 evaluation summary",
        "",
        "| Study | Evidence | Primary metric | Full | Strongest control | Difference | Within-study Holm p |",
        "|---|---|---|---:|---|---:|---:|",
    ]
    decisions = [
        "# ICML 2027 evidence review",
        "",
        "A positive decision requires all registered checks, a strict primary improvement over every control and ablation, and Holm p ≤ 0.05 both within the study and across the four primary families. The across-study family includes all primary comparisons and assigns p = 1 to unavailable tests. This screen gives no publication guarantee.",
        "",
    ]
    family = {}
    for stage in ORDER:
        d = records[stage]
        spec = d["spec"]
        t = d["statistics"].get(spec["primary"], {})
        for m in methods(spec)[1:]:
            family[stage, m] = t.get("contrasts", {}).get(m, {}).get("p", 1.0)
    corrected = dict(zip(family, holm(list(family.values())), strict=True))
    for stage, folder in ORDER.items():
        d = records[stage]
        s = d["spec"]
        k, full = s["primary"], s["full"]
        t = d["statistics"].get(k)
        best = t["best"] if t else "—"
        mean = fmt(t["means"][full]["mean"]) if t else "—"
        row = t["contrasts"].get(best) if t else None
        delta = fmt(row["difference"]) if row else "—"
        p = fmt(row["holm_p"]) if row else "—"
        lines += [
            f"| [{full}]({folder}/REPORT_v5.md) | {label(d)} | {k} | {mean} | {best} | {delta} | {p} |"
        ]
        decisions += ["## " + full, ""]
        if not row:
            decisions += ["Test locked after the development screen.", ""]
        else:
            ok = not d["failed"] and all(
                s["metrics"][k] * v["difference"] > 0
                and max(corrected[stage, m], v["holm_p"]) <= 0.05
                for m, v in t["contrasts"].items()
            )
            decisions += [
                "Primary evidence meets the screen."
                if ok
                else "Insufficient evidence for the full primary claim.",
                "",
                "Across-study Holm p on `" + k + "`",
                "",
            ]
            decisions.extend(
                f"- {m}  {fmt(corrected[stage, m])}" for m in t["contrasts"]
            )
            decisions.append("")
        if d["failed"]:
            decisions += ["- " + clean(m) for m in d["failed"]] + [""]
    lines += [
        "",
        "Differences use full minus control. A control is selected descriptively for this table. Each study report retains the entire registered family. See the [evidence review](ICML2027_V5_VERDICT.md).",
        "",
    ]
    return "\n".join(lines), "\n".join(decisions)
