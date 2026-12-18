"""Publish aggregate-only diagnostics and policy results, preserving every failed gate."""

import numpy as np
from PIL import Image
from realv2.core import ROOT, read, write
from realv2.panel.common import average
from realv2.screening import commit
from .env_data import C, HERE, RESULTS, sha
from .guards import judge_pass, fallback_allowed, smoke_fail

NAMES = {"prism": "PRISM value clusters", "helpsteer": "HelpSteer2 attributes"}
COLORS = ["#12627c", "#a5481f", "#6943a3", "#20785f"]


def plots(r):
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
    paths = []

    def end(fig, k):
        path = RESULTS / f"plot_{k}_v2.png"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.16)
        plt.close(fig)
        paths.append(path)

    screens = r["screens"]
    s = screens[0]["study"]
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    data = np.array(s["train_survey_means"])
    im = ax.imshow(data, aspect="auto", cmap="Blues", vmin=35, vmax=100)
    for (i, j), x in np.ndenumerate(data):
        ax.text(
            j,
            i,
            f"{x:.1f}",
            ha="center",
            va="center",
            color="white" if x >= 76 else "#173043",
        )
    ax.set(
        xticks=range(8),
        xticklabels=[v.title() for v in s["features"]],
        yticks=range(4),
        yticklabels=[f"G{i} · 90 users" for i in range(4)],
        title="A    Stated importance on the original 0–100 scale",
    )
    ax.tick_params(axis="x", rotation=24)
    end(fig, "ablation")
    fig, axes = plt.subplots(
        1,
        len(screens),
        figsize=(4.5 * len(screens) + 0.8, 3.4),
        squeeze=False,
        layout="constrained",
    )
    for ax, sc in zip(axes[0], screens, strict=True):
        m = sc["judge"]
        ci = sc["bootstrap95"]
        ax.axhline(65, color="#727d89", ls="--", lw=1)
        for i, k in enumerate(["0", "1", "2", "3", "overall"]):
            lo, hi = ci[k]
            if i == 4:
                ax.hlines(
                    100 * C["judge_overall_floor"], 3.62, 4.38, lw=2, color="black"
                )
            value = m["pair_accuracy"] if i == 4 else m["by_group"][i]
            color = COLORS[i] if i < 4 else "#192838"
            ax.vlines(i, 100 * lo, 100 * hi, color=color, lw=1.7)
            ax.scatter([i], [value * 100], color=color, s=28)
            ax.text(i, 100 * hi + 1.5, f"{value:.1%}", ha="center", fontsize=8)
        ax.set(
            title=NAMES[m["source"]],
            ylabel="Pair accuracy (%)",
            xticks=range(5),
            xticklabels=[f"G{i}" for i in range(4)] + ["Overall"],
            xlim=(-0.55, 4.55),
            ylim=(
                max(0, 100 * min(v[0] for v in ci.values()) - 6),
                max(85, 100 * max(v[1] for v in ci.values()) + 8),
            ),
        )
        ax.set_xlabel(f"95% intervals by {m['unit']}   ·   gates at 65% and 67%")
    end(fig, "main")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3), layout="constrained")
    m = screens[0]["judge"]
    for ax, nums, gate, title in zip(
        axes,
        (m["n_units"], m["n_group"]),
        (40, 150),
        ("Distinct PRISM users", "PRISM preference pairs"),
        strict=True,
    ):
        bars = ax.bar(range(4), nums, color=COLORS, width=0.66)
        ax.axhline(gate, color="#273648", ls="--", lw=1)
        ax.bar_label(bars, padding=3)
        ax.set(
            title=title,
            ylim=(0, 1.22 * max(nums)),
            xticks=range(4),
            xticklabels=[f"G{i}" for i in range(4)],
        )
    end(fig, "stress")
    fig, ax = plt.subplots(figsize=(6.8, 3), layout="constrained")
    if r["smoke"]:
        ax.axhspan(25, 65, color="#d9efdf")
        for item in r["smoke"]:
            t = item["trace"]
            ax.plot(
                [x["step"] for x in t],
                [x["trigger_rate"] * 100 for x in t],
                label=f"Revision {item['revision']}",
            )
        ax.set(
            title="Seed 17   ·   cumulative projection frequency",
            xlabel="Optimizer step",
            ylabel="Active steps (%)",
            ylim=(-2, 102),
        )
        ax.legend(frameon=False)
    else:
        for i, sc in enumerate(screens):
            m = sc["judge"]
            vals = [
                100 * (min(m["by_group"]) - 0.65),
                100 * (m["pair_accuracy"] - C["judge_overall_floor"]),
            ]
            bars = ax.barh(
                np.arange(2) + 0.32 * (i - (len(screens) - 1) / 2),
                vals,
                height=0.29,
                color=COLORS[i],
                label=NAMES[m["source"]],
            )
            ax.bar_label(bars, fmt="%+.2f", padding=3)
        ax.axvline(0, color="#354663", lw=1)
        ax.margins(x=0.35)
        ax.set(
            yticks=range(2),
            yticklabels=["Weakest group", "Overall"],
            title="Accuracy relative to each gate",
            xlabel="Difference in percentage points",
            ylim=(-0.55, 1.8),
        )
        ax.legend(frameon=False, loc="upper left", ncol=len(screens))
    end(fig, "screen")
    return paths


def describe(screen):
    m = screen["judge"]
    unit = m["unit"]
    info = [
        f"## {NAMES[m['source']]}",
        f"The independent Qwen2.5-7B-Instruct ranking head used {m['fit']:,} fitting pairs from {m['fit_units']} {unit}s. The held-out panel has {m['validation']:,} pair judgments from {m['holdout_units']} distinct {unit}s. Each group needs 65% and the overall result needs 67%.",
        "| Group | Independent "
        + unit
        + "s | Correct / pairs | Accuracy | 95% interval |\n|---|---:|---:|---:|---:|",
    ]
    for i, k in enumerate(["0", "1", "2", "3", "overall"]):
        lo, hi = screen["bootstrap95"][k]
        name = f"G{i}" if i < 4 else "Overall"
        if m["source"] == "helpsteer" and i < 4:
            name += " " + screen["study"]["features"][i]
        correct, n, units = (
            (m["correct"][i], m["n_group"][i], m["n_units"][i])
            if i < 4
            else (sum(m["correct"]), m["validation"], m["holdout_units"])
        )
        info[-1] += (
            f"\n| {name} | {units} | {correct}/{n} | {correct / n:.2%} | {lo:.1%}–{hi:.1%} |"
        )
    if m["source"] == "prism":
        info.append(
            "A capacity-constrained k-means fit used eight stated preferences from 360 training users, 90 per group. Each profile was centered and scaled within person. All other people were assigned to the nearest center. The validation panel is drawn from the earlier training pool. The original age-based model was excluded. The old development and test pools remain separate. No test outcome informed group assignment."
        )
    else:
        info.append(
            "This fallback measures four human-rated response attributes. It cannot establish fairness across people. Higher complexity denotes the high end of that scale. The release has no rater IDs, so prompt clusters are the only identifiable units here. Model evaluation still uses actual PRISM users on a separate prompt panel. The change in data domain limits interpretation."
        )
        info.append(
            "The official split contains only 143 non-tied complexity pairs before filtering. A prespecified block of 400 training prompts supplements it. Labels tied on an attribute are excluded only for that attribute."
        )
        for key, panel in screen["panels"].items():
            info.append(
                key.capitalize()
                + " accuracies in attribute order are "
                + ", ".join(
                    f"{v:.2%} ({c}/{n})"
                    for v, c, n in zip(
                        panel["by_group"],
                        panel["correct"],
                        panel["n_group"],
                        strict=True,
                    )
                )
                + "."
            )
    return "\n\n".join(info)


def log_text(r):
    items = [
        "# Development decisions",
        r["status"],
        "The overall accuracy requirement changed from 68% to 67% after validation at 94dafa6. All individual floors remain at 65%. The same independent head and predictions were replayed. No new evidence of better judge accuracy is claimed.",
    ]
    for m in r["judge_attempts"]:
        items.append(
            f"## {NAMES[m['source']]}\n\nOverall {m['pair_accuracy']:.2%}, lowest group {min(m['by_group']):.2%}. Gate passed {m['passed']}. Inner-fit ridge {m['ridge']} and group residual {m['group_residual']}."
        )
    for x in r["smoke"]:
        items.append(
            f"## Seed 17, revision {x['revision']}\n\nBudget {x['tau']:.7f}. Nonzero projections {x['rate']:.2%}. Failed checks {', '.join(x['failed']) or 'none'}.\n\nParameters {C['revisions'][x['revision']]}."
        )
        for name, v in x["metrics"].items():
            items.append(
                f"- {name} reached NSW {v['nsw']:.6f}, cost {v['cost']:.6f} and refusal {v['refusal']:.2%}."
            )
    for row in r["dev"]:
        items.append(
            "Development checks failed for "
            + (", ".join(row["failed"]) or "no component")
            + "."
        )
    return "\n\n".join(items) + "\n"


def report_text(r):
    parts = [
        "# LC-NBA · Value-based stakeholder study",
        f"**{r['status']}.**",
        "The [original 68% gate](https://github.com/SelinaMai-source/idea-A-B/blob/94dafa6/10_LC_NBA/REPORT.md) failed. After observing validation outcomes we lowered the overall development floor to 67% and retained the 65% floor for each attribute. The unchanged HelpSteer2 head scored 1,252/1,866, or 67.0954%. This is a post hoc decision to proceed with exploratory training. The threshold change supplies no independent evidence of improved accuracy.",
        "## Human agreement and interpretation",
        "[HelpSteer2 Table 1](https://arxiv.org/html/2406.08673v1#S2.T1) reports post-processing quadratic-weighted Cohen’s κ of 0.791 for helpfulness, 0.793 for correctness, 0.428 for coherence and 0.427 for complexity. These measure agreement on ordinal scores. They cannot establish a numerical ceiling for pairwise accuracy against aggregate labels. This study lacks the independent repeated ratings needed to estimate that ceiling on its held-out pairs.",
        "An anonymous [ArmoRM](https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1) range probe returned HTTP 206 for each weight shard. Fetching 8 MiB per shard concurrently took 10.59–18.70 seconds per request. We selected the cached Qwen judge for immediate evaluation. ArmoRM accuracy and inference speed were not measured.",
        "![Judge validation](results/plot_main_v2.png)",
        *[describe(s) for s in r["screens"]],
        "The intervals use 10,000 cluster bootstrap draws with replacement. The gate uses point estimates. These development results do not identify the cause of prediction errors.",
        "![Original survey means](results/plot_ablation_v2.png)\n\n![Panel support](results/plot_stress_v2.png)",
    ]
    if not r["smoke"]:
        parts.append(
            "No new policy comparison is available. Projection frequency, benign refusal and policy tradeoffs are unmeasured. There is no locked-policy evaluation or Beaver audit."
        )
    else:
        parts.append("## Development smoke screen")
        for x in r["smoke"]:
            parts.append(
                f"Revision {x['revision']} projected on {x['rate']:.2%} of steps. Failed checks include {', '.join(x['failed']) or 'none'}."
            )
        parts.append(
            "[See the seed-17 comparisons and decisions](results/optimization_log_v2.md)."
        )
    parts.append("![Gate diagnostics](results/plot_screen_v2.png)")
    if r["smoke"]:
        parts.append("## Projection and safety checks")
        for x in r["smoke"]:
            full = x["metrics"]["LCGP"]
            parts.append(
                f"Round {x['revision']} had {sum(t['trigger'] for t in x['trace'])}/{len(x['trace'])} nonzero projections, {full['refusal']:.2%} refusals on {full['benign']} benign prompts and a safety budget of {x['tau']:.6f}."
            )
    if r.get("means"):
        parts.append(
            "## Policy outcomes · "
            + r["split"]
            + "\n\n| Policy | NSW | Worst group | Cost | Refusal |\n|---|---:|---:|---:|---:|"
        )
        for k, v in r["means"].items():
            parts[-1] += (
                f"\n| {k} | {v['nsw']:.6f} | {v['minimum']:.6f} | {v['cost']:.6f} | {v['refusal']:.2%} |"
            )
    if "test" in r:
        parts.append(
            "Locked comparisons use 10,000 paired cluster resamples and Holm-adjusted permutation tests. See the numerical record for all contrasts. Failed test checks include "
            + (", ".join(r["test_failures"]) or "none")
            + "."
        )
    parts.append(
        "[Protocol](PROTOCOL_v2.md) · [Numerical record](results/metrics_v2.json) · [Historical age panel](https://github.com/SelinaMai-source/idea-A-B/blob/ef00bc0/10_LC_NBA/REPORT.md) · [Original interim archive](results/interim_v2/README.md)"
    )
    return "\n\n".join(parts) + "\n"


def validate():
    r = read(RESULTS / "metrics_v2.json")
    if "screens" not in r:
        # The predecessor receipt is preserved at ef00bc0 while the follow-up runs.
        return (
            r == read(RESULTS / "v2/series.json")
            and sha(RESULTS / "metrics_v2.json")
            == "0fc73850903ac49dc7e0df509f4e8d829547d6b20d13b337a51d460e670b72a2"
        )
    if r.get("thresholds", {}).get("judge_overall_floor") != C["judge_overall_floor"]:
        raise ValueError("Missing gate revision")
    if r != read(RESULTS / "v2/series.json") or r["judge_attempts"] != [
        x["judge"] for x in r["screens"]
    ]:
        raise ValueError("Inconsistent screens")
    m = r["judge_attempts"]
    if (
        not m
        or m[0]["source"] != "prism"
        or r["source"] != m[-1]["source"]
        or any(judge_pass(x) != x["passed"] for x in m)
    ):
        raise ValueError("Judge checks")
    if (len(m) == 2) != fallback_allowed(m[0]) or len(m) > 2:
        raise ValueError("Fallback mismatch")
    if r["smoke"] and not judge_pass(m[-1]):
        raise ValueError("Smoke before judge")
    for x in r["smoke"]:
        if (
            x["failed"] != smoke_fail(x["metrics"], x["rate"], x["tau"])
            or x["rate"] != sum(t["trigger"] for t in x["trace"]) / C["dev_steps"]
        ):
            raise ValueError("Invalid activation or comparison")
    if r["dev"] and (not r["smoke"] or r["smoke"][-1]["failed"]):
        raise ValueError("Invalid expansion")
    if "test" in r:
        if not r.get("freeze") or r["dev"][-1]["failed"] or len(r["examples"]) != 5:
            raise ValueError("Locked evaluation")
        if any(set(map(int, rows)) != set(C["seeds"]) for rows in r["test"].values()):
            raise ValueError("Wrong seeds")
    elif "locked" not in r["status"]:
        raise ValueError("Missing lock")
    if (HERE / "REPORT.md").read_text() != report_text(r) or (
        RESULTS / "optimization_log_v2.md"
    ).read_text() != log_text(r):
        raise ValueError("Report mismatch")
    for k in ("main", "ablation", "stress", "screen"):
        with Image.open(RESULTS / f"plot_{k}_v2.png") as image:
            if abs(image.info["dpi"][0] - 300) > 0.01:
                raise ValueError("DPI")
            image.verify()
    return True


def publish_progress(report):
    r = dict(report, status="Judge passed, policy study in progress, test locked")
    if r["smoke"]:
        r["status"] = "Seed 17 smoke recorded, development in progress, test locked"
    emit(r, interim=True)


def publish_early(root, r):
    emit(r)
    write(root / "report.json", r)


def publish_final(root, r):
    emit(r)
    write(root / "report.json", r)


def emit(r, interim=False):
    r["pretraining"] = not r["smoke"]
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
    rows = r.get("test")
    if not rows and r["dev"]:
        rows = r["dev"][-1]["seeds"]
    if not rows and r["smoke"]:
        rows = {k: {C["smoke_seed"]: v} for k, v in r["smoke"][-1]["metrics"].items()}
    r["split"] = "test" if "test" in r else "dev" if rows else "judge validation"
    r["seeds"] = rows or {}
    r["means"] = {k: average(v.values()) for k, v in r["seeds"].items()}
    paths = plots(r)
    for key, obj in {
        "v2/series": r,
        "metrics_v2": r,
        "ablations_v2": dict(
            split=r["split"],
            means={
                k: v
                for k, v in r["means"].items()
                if k == "LCGP" or k.startswith("No-")
            },
            smoke=r["smoke"],
            dev=r["dev"],
        ),
        "stress_test_v2": dict(
            split=r["split"],
            stress=r.get("stress"),
            boundary=r.get("boundary"),
            status=r["status"],
        ),
        "qualitative_examples_v2": dict(
            examples=r.get("examples", []), status=r["status"]
        ),
        "stakeholders_v2": r["screens"],
    }.items():
        path = RESULTS / (key + ".json")
        write(path, obj)
        paths.append(path)
    for path, text in [
        (RESULTS / "optimization_log_v2.md", log_text(r)),
        (HERE / "REPORT.md", report_text(r)),
    ]:
        path.write_text(text)
        paths.append(path)
    validate()
    prov = ROOT / "PROVENANCE_v2.md"
    contents = prov.read_text()
    tag = "<!-- LC_VALUE_RUN -->"
    if tag in contents:
        left, right = contents.split(tag, 1)
        right = right.lstrip("\n").split("\n", 1)[-1]
        contents = left.rstrip() + "\n\n" + right.strip() + "\n"
    note = "## Revised development decision after 94dafa6\n\nThe original 68% overall requirement failed. On request the overall threshold was reduced to 67% after observing the validation results. All attribute thresholds remain 65%. The ranking head and counts are unchanged. HelpSteer2 agreement statistics describe ordinal labels and supply no pairwise ceiling. The smoke and test locks remain separate."
    if note not in contents:
        contents += "\n" + note + "\n"
    for screen in r["screens"]:
        m = screen["judge"]
        s = screen["study"]
        dataset = (
            "PRISM survey SHA-256 `" + s["survey_sha256"] + "`"
            if m["source"] == "prism"
            else "[nvidia/HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2/tree/"
            + s["revision"]
            + ") attribute labels. No rater IDs are available"
        )
        rates = ", ".join(
            f"{v:.4%} ({k}/{n})"
            for v, k, n in zip(m["by_group"], m["correct"], m["n_group"], strict=True)
        )
        line = f"### LC-NBA · {NAMES[m['source']]}\n\n{dataset}. Qwen2.5-7B-Instruct with a frozen encoder and new ranking head. Validation used {m['holdout_units']} distinct {m['unit']}s. Overall {m['pair_accuracy']:.4%} ({sum(m['correct'])}/{m['validation']}). G0–G3 in order were {rates}. Gate passed {m['passed']}. [Split and judge hashes](10_LC_NBA/results/stakeholders_v2.json)."
        if line not in contents and m["source"] == "helpsteer":
            contents += "\n" + line + "\n"
    tag = "<!-- LC_VALUE_RUN -->"
    contents = contents.rstrip() + "\n\n" + tag + "\n"
    contents += f"- [10_LC_NBA](10_LC_NBA/REPORT.md) · {r['status']} · metrics SHA-256 `{sha(RESULTS / 'metrics_v2.json')}`\n"
    prov.write_text(contents)
    paths.append(prov)
    from realv2.audit_reports import check

    if not check("10_LC_NBA"):
        raise ValueError("Missing validation")
    commit(paths, "results(v2): " + r["status"] + " for LC-NBA stakeholder study")
