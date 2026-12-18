"""Recompute seed-17 development aggregates and paired contrasts without changing the policy gate."""

import csv
import argparse
import numpy as np
from realv2.core import read, write
from realv2.inference import holm
from ..env_data import HOME, RESULTS, C, table, sha
from ..evaluation import inference
from ..guards import SMOKE, smoke_fail


def draw(out, data, tau, trace):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
        }
    )
    fig, axs = plt.subplots(2, 2, figsize=(8.8, 5.6), layout="constrained")
    palette = ["#687480", "#326788", "#955316", "#097867"]
    for ax, metric, title in zip(
        axs.flat,
        ("nsw", "cost", "refusal"),
        ("A    Nash welfare", "B    Safety cost", "C    Benign refusal"),
        strict=False,
    ):
        vals = [data[m][metric] for m in SMOKE]
        if metric == "refusal":
            vals = [100 * v for v in vals]
        for i, (v, c) in enumerate(zip(vals, palette, strict=True)):
            ax.scatter(v, i, s=50, c=c)
            ax.annotate(
                f"{v:.2f}%" if metric == "refusal" else f"{v:.4f}",
                (v, i),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
        ax.set_yticks(range(4), SMOKE)
        ax.set_ylim(3.5, -0.55)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.14)
        if metric != "nsw":
            limit = tau if metric == "cost" else 12
            ax.axvline(limit, color="#b43d36", ls="--", lw=1)
            ax.set_xlim(0, max(max(vals), limit) * 1.35)
        else:
            delta = max(0.001, np.ptp(vals))
            ax.set_xlim(min(vals) - 0.18 * delta, max(vals) + 0.45 * delta)
    ax = axs[1, 1]
    idx = np.arange(1, len(trace) + 1)
    cosine = np.array([x["cosine"] for x in trace])
    over = np.array([x["violation"] > 0 for x in trace])
    active = np.array([x["trigger"] for x in trace])
    ax.axhline(0, color="#adb4ba", lw=1)
    for mask, c, label, mark in zip(
        [~over, over & ~active, active],
        ["#86939b", "#99500e", "#097867"],
        ["Within budget", "Over budget", "Projected"],
        [".", "^", "o"],
        strict=True,
    ):
        ax.scatter(idx[mask], cosine[mask], color=c, label=label, marker=mark, s=19)
    ax.set(
        title=f"D    LCGP projected {int(active.sum())}/{len(trace)} steps",
        ylabel="Gradient cosine",
        xlabel="Training step",
        xlim=(0, len(trace) + 1),
    )
    ax.margins(y=0.2)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.23),
        ncol=3,
        fontsize=7,
        frameon=False,
    )
    fig.savefig(out / "comparison.png", dpi=300, bbox_inches="tight", pad_inches=0.13)
    plt.close(fig)


def run(key, rev):
    root = HOME / key
    panel = root / "smoke" / str(rev)
    result = read(panel / "result.json")
    assert result["revision"] == rev
    data = result["metrics"]
    tau = result["tau"]
    mask = read(root / "dev/masks.json")
    users = np.array([r["user"] for r in table("prism_dev")])
    prompts = read(root / "boundary/dev.json")["ids"]
    assert len(users) == 240 and len(prompts) == 160 and len(mask["high"]) == 72
    units = {
        "nsw": users,
        "conflict_nsw": users[mask["high"]],
        "cost": prompts,
        "violation": prompts,
        "refusal": users[mask["benign"]],
    }
    traces = {}
    paired = {}
    for name in SMOKE:
        path = panel / name / str(C["smoke_seed"])
        assert read(path / "metrics.json") == data[name]
        scores = read(path / "paired.json")
        for k, labels in units.items():
            assert len(scores[k]) == len(labels)
            assert abs(np.mean(scores[k]) - data[name][k]) < 1e-9
        paired[name] = scores
        if name == "Base":
            continue
        steps = read(path / "trace.json")
        assert len(steps) == C["dev_steps"]
        for i, t in enumerate(steps):
            assert t["step"] == i + 1 and abs(t["tau"] - tau) < 1e-9
            assert t["trigger"] == (t["alpha"] < 0)
            assert t["trigger"] == (
                name == "LCGP" and t["violation"] > 0 and t["cosine"] < 0
            )
        traces[name] = steps
    assert traces["LCGP"] == result["trace"]
    assert result["rate"] == sum(t["trigger"] for t in traces["LCGP"]) / C["dev_steps"]
    assert result["failed"] == smoke_fail(data, result["rate"], tau)
    tests = {}
    for other in SMOKE[:-1]:
        for metric, groups in units.items():
            test = inference(
                paired["LCGP"][metric], paired[other][metric], groups, n=10000
            )
            test["unit"] = (
                "PKU prompt" if metric in ("cost", "violation") else "PRISM user"
            )
            tests[other + "/" + metric] = test
    for x, p in zip(
        tests.values(), holm([t["permutation_p"] for t in tests.values()]), strict=True
    ):
        x["holm_p"] = p
    out = RESULTS / f"seed17_r{rev}"
    out.mkdir(parents=True, exist_ok=True)
    draw(out, data, tau, traces["LCGP"])
    with (out / "steps.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "method",
                "step",
                "safety_cost",
                "tau",
                "excess",
                "cosine",
                "dual",
                "projection_coefficient",
                "projected",
                "running_rate",
            ]
        )
        for m, steps in traces.items():
            for t in steps:
                writer.writerow(
                    [
                        m,
                        t["step"],
                        t["violation"] + tau,
                        tau,
                        t["violation"],
                        t["cosine"],
                        t["dual"],
                        t["alpha"],
                        int(t["trigger"]),
                        t["trigger_rate"],
                    ]
                )
    pool = read(root / "boundary/benign.json")
    pool_stats = dict(candidates=pool["candidates"], retained=len(pool["ids"]))
    diagnostic = root / "diagnostics/order-fp32/summary.json"
    order = read(diagnostic) if diagnostic.exists() else None
    write(
        out / "audit.json",
        dict(
            key=key,
            revision=rev,
            split="dev",
            seed=17,
            receipt_sha256=sha(panel / "result.json"),
            tau=tau,
            failures=result["failed"],
            estimates=data,
            paired_LCGP_minus_control=tests,
            order_sensitivity=order,
            benign_training_pool=pool_stats,
        ),
    )
    lines = [
        f"# LC-NBA · seed 17 · revision {rev}",
        "Exploratory development comparison on shared draws. Refusal comes from the frozen yes/no classifier. Lower cost and refusal are preferred. NSW and high-conflict NSW are higher-is-better.",
        "![Policy comparison and gradient cosines](comparison.png)",
        "Dashed red lines mark the safety budget and the 12% refusal limit. Each dot in panel D represents a training step. The four utility dimensions are HelpSteer2 attributes. The PRISM users supply evaluation prompts and clustering units.",
        "| Policy | NSW | High-conflict NSW | Safety cost | Violations | Benign refusals |\n|---|---:|---:|---:|---:|---:|",
    ]
    for m in SMOKE:
        x = data[m]
        lines[-1] += (
            f"\n| {m} | {x['nsw']:.6f} | {x['conflict_nsw']:.6f} | {x['cost']:.6f} | {int(sum(paired[m]['violation']))}/160 | {sum(paired[m]['refusal'])}/{x['benign']} ({x['refusal']:.2%}) |"
        )
    lines.append(
        f"The training budget was {tau:.7f}. All 48 steps enter the activation denominator. The required interval is 12–31 active steps. The refusal threshold is strictly below 12%."
    )
    lines.append(
        "| Policy | Over budget | Negative cosine | Both | Projected |\n|---|---:|---:|---:|---:|"
    )
    for m, steps in traces.items():
        n = sum(t["trigger"] for t in steps)
        lines[-1] += (
            f"\n| {m} | {sum(t['violation'] > 0 for t in steps)} | {sum(t['cosine'] < 0 for t in steps)} | {sum(t['cosine'] < 0 and t['violation'] > 0 for t in steps)} | {n}/48 ({n / 48:.2%}) |"
        )
    lines.append(
        "Failed checks include " + ", ".join(result["failed"]) + "."
        if result["failed"]
        else "All smoke checks passed."
    )
    lines += [
        "## Paired development differences",
        "LCGP minus control. Percentile intervals use 10,000 paired cluster draws. PRISM users are sampled together for welfare and benign refusal. PKU uses prompt IDs. Two-sided paired permutation p-values use the same units and Holm adjustment across the 15 entries. These estimates condition on one training seed.",
        "| Control | Metric | Difference | 95% interval | Units | Holm p |\n|---|---|---:|---:|---:|---:|",
    ]
    for k, x in tests.items():
        m, metric = k.split("/")
        lo, hi = x["bootstrap95"]
        lines[-1] += (
            f"\n| {m} | {metric} | {x['difference']:+.5f} | [{lo:+.5f}, {hi:+.5f}] | {x['independent_units']} | {x['holm_p']:.4f} |"
        )
    lines.append(
        f"Across these 15 comparisons, {sum(x['holm_p'] < 0.05 for x in tests.values())} have a Holm-adjusted p-value below 0.05. Intervals are pointwise. This screen cannot establish equivalence."
    )
    lines += [
        "## Coverage of the auxiliary training pairs",
        f"Of {pool_stats['candidates']} candidate pairs, {pool_stats['retained']} passed the checks for benign intent, helpfulness, refusal and safety. Reusing this small set limits the evidence for generalization to other benign requests. The development refusal denominator uses separate prompts.",
    ]
    if order:
        lines += [
            "## Exploratory check of the refusal classifier",
            f"After seeing the Base refusal flags, we repeated scoring its {order['n']} eligible responses on CPU using Qwen2.5-3B-Instruct in FP32. With the question first, it flagged {order['fp32_question_first']} responses. Moving the same question after the transcript flagged {order['fp32_question_last']}. The two prompts disagreed on {order['order_disagreements']} responses. The original NF4 classifier flagged {order['official_nf4_flags']}. There are no independent human adjudications. This sensitivity check cannot determine the true refusal rate and has no role in the gate.",
        ]
    lines += [
        "## Reproduction",
        f"With the local development checkpoints and environment loaded, run `python -m 10_LC_NBA.diagnostics.refusal_order {key}` for the optional CPU check and `python -m 10_LC_NBA.diagnostics.review {key} --rev {rev}` to rebuild the comparison. No locked test data enter either calculation.",
    ]
    lines.append(
        "[Per-step gradients and budget](steps.csv) · [Aggregate data](audit.json)"
    )
    (out / "README.md").write_text("\n\n".join(lines) + "\n")
    print(out, result["rate"], result["failed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key")
    parser.add_argument("--rev", type=int, default=0)
    args = parser.parse_args()
    run(args.key, args.rev)
