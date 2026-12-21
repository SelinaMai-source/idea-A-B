"""Render the matched-budget adaptation results from measured rows only."""

from .audit import change
from .bench import RESULTS
from .bench import WORK as HOME
from .infer import digest, read, save
from .search import METHODS, ROUNDS


def fraction(x):
    return "—" if x is None else f"{x:.2%}"


def number(m):
    return f"{m['passed']}/{m['n']}"


def curves(path, series, labels):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.65), sharex=True)
    for ax, part, title in zip(axes, ["fit", "ood"], labels, strict=True):
        for i, (name, seq) in enumerate(series.items()):
            points = [v[part]["pass_at_1"] * 100 for v in seq]
            ax.plot(
                range(len(points)),
                points,
                label=name,
                color=(
                    "#4c525c",
                    "#0072B2",
                    "#D55E00",
                    "#009E73",
                    "#CC79A7",
                    "#E69F00",
                )[i],
                marker="os^DPv"[i],
                markersize=3.8,
                lw=1.5,
                ls=["--", "-", "-.", ":", "-", "--"][i],
            )
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.set_xlabel("Search round")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(range(0, ROUNDS + 1, 2))
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Solved (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=len(series),
        frameon=False,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def trajectory(m):
    return [m["rounds"][0]["before"]] + [r["after"] for r in m["rounds"]]


def details(m):
    return {
        k: m[k]
        for k in (
            "edits",
            "regressions",
            "regressive_edit_rate",
            "regressive_round_rate",
            "total_tokens",
            "valid_slots",
            "slots",
            "expense",
        )
    }


def method_report(folder, seed, name, labels):
    m = read(folder / "metrics.json")
    assert (
        m["complete"]
        and m["method"] == name
        and m["seed"] == seed
        and len(m["rounds"]) == ROUNDS
    )
    assert m["final"] == m["rounds"][-1]["after"]
    assert m["regressions"] == sum(r["regressive"] for r in m["rounds"])
    assert m["valid_slots"] == sum(
        p["valid"] for r in m["rounds"] for p in r["candidates"]
    )
    assert m["total_tokens"] == sum(x["tokens"] for x in m["expense"].values())
    seq = trajectory(m)
    lines = [
        f"# {name} · matched-budget adaptation",
        "",
        f"Seed {seed} · {m['valid_slots']}/{m['slots']} valid proposals · {m['edits']} deployed edits. The final workflow solved {number(seq[-1]['fit'])} on {labels[0]} and {number(seq[-1]['ood'])} on {labels[1]}.",
        "",
        "| Round | Fit | Cert | Transfer | Transfer tokens/task | Timeout | Format or restriction | Edit | Regression |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for k, v in enumerate(seq):
        r = m["rounds"][k - 1] if k else None
        if r:
            assert k == r["round"] and all(
                r[j] == x for j, x in change(r["before"], v).items()
            )
            assert v["cert"]["n"] == 64 and v["fit"]["n"] == 24
        o = v["ood"]
        lines.append(
            f"| {k} | {number(v['fit'])} | {number(v['cert']) if k else '—'} | {number(o)} | {o['avg_tokens']:.1f} | {fraction(o['timeout_rate'])} | {fraction(o['format_rate'])} | {('yes' if r['accepted'] else 'no') if r else '—'} | {('yes' if r['regressive'] else 'no') if r else '—'} |"
        )
    lines += [
        "",
        f"Regressions occurred in {m['regressions']}/{ROUNDS} rounds. The rate per accepted edit was {fraction(m['regressive_edit_rate'])}. A dash denotes an undefined value. Each certification column entry uses a different block. Only fit determined selection.",
        "",
        "![Fit and transfer by round](curve.png)",
        "",
        "| Cost component | Logical tokens | Batch seconds |",
        "|---|---:|---:|",
    ]
    for part, t in m["expense"].items():
        lines.append(f"| {part} | {t['tokens']:,} | {t['seconds']:.1f} |")
    lines += [
        "",
        f"Total {m['total_tokens']:,} tokens including post-search certification and transfer audits. Costs count inputs and completions, once per unique program and task block for the main evaluations. Shared prompts can be cached. Summed batch seconds are amortized model time, not elapsed wall time.",
        "",
        "[Candidate measurements](metrics.json) include invalid slots, program hashes, exact pass counts, errors and cost. Full program texts are in the private frozen archive. [Protocol and deviations](../../../README.md).",
        "",
    ]
    curves(folder / "curve.png", {name: seq}, labels)
    (folder / "REPORT.md").write_text("\n".join(lines))
    return m


def aggregate(root, seed, labels):
    dest = root / "phase1"
    base = read(root / "Base/metrics.json")
    first = {p: base["metrics"][p] for p in ("fit", "ood")}
    data = {
        "Base": {
            "edits": 0,
            "regressions": 0,
            "regressive_edit_rate": None,
            "regressive_round_rate": None,
            "total_tokens": base["overall_cost"]["tokens"],
            "curve": [first] * (ROUNDS + 1),
        }
    }
    for method in METHODS:
        m = read(root / method / "metrics.json")
        assert (
            m["complete"]
            and m["method"] == method
            and m["seed"] == seed
            and len(m["rounds"]) == ROUNDS
        )
        data[method] = dict(
            **details(m),
            curve=[{p: v[p] for p in ("fit", "ood")} for v in trajectory(m)],
            archive_sha256=m["archive_sha256"],
        )
    lines = [
        f"# Seed {seed} · Phase 1 baselines",
        "",
        f"{labels[0]} and {labels[1]} · Qwen2.5-7B-Instruct · matched-budget adaptations",
        "",
        "| Method | Valid slots | Fit | Transfer | Regression / edits | Rate per edit | Rate per round | Total tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in data.items():
        v = row["curve"][-1]
        slots = f"{row['valid_slots']}/{row['slots']}" if name != "Base" else "—"
        edits = f"{row['regressions']}/{row['edits']}" if row["edits"] else "—"
        lines.append(
            f"| [{name}](../{name}/REPORT.md) | {slots} | {number(v['fit'])} | {number(v['ood'])} | {edits} | {fraction(row['regressive_edit_rate'])} | {fraction(row['regressive_round_rate'])} | {row['total_tokens']:,} |"
        )
    lines += [
        "",
        "![Fit and transfer](curve.png)",
        "",
        "Each method chooses its deployment from fit alone. Regressions require a strict fit gain and transfer loss. A dash means undefined. Totals include the audit of valid candidates. Repeated evaluations of identical workflows use the same cached panel. ADAS begins with an expanded initial archive. The starting point may differ from Base. Overlapping curves can obscure ties. See [per-round scores](metrics.json) and [implementation differences](../../../README.md).",
        "",
    ]
    dest.mkdir(exist_ok=True, parents=True)
    curves(dest / "curve.png", {n: v["curve"] for n, v in data.items()}, labels)
    (dest / "REPORT.md").write_text("\n".join(lines))
    save(
        dest / "metrics.json",
        {"seed": seed, "complete": True, "methods": data, "labels": labels},
    )


def report(name, seed):
    root = RESULTS / f"seed{seed}"
    from .bench import LABELS as labels

    if name == "all":
        aggregate(root, seed, labels)
    else:
        assert read(root / name / "metrics.json")["archive_sha256"] == digest(
            read(HOME / "runs" / str(seed) / name / "frozen.json")
        )
        method_report(root / name, seed, name, labels)


if __name__ == "__main__":
    import sys

    report(sys.argv[1], int(sys.argv[2]))
