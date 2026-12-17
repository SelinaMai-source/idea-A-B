"""Serialize metrics before rendering. Stage only named aggregate files."""

import hashlib
import subprocess

from .core import ROOT, read, write
from .panel.common import average

SPEC = {
    "04": ("BASC-v2", "reward", "drift", "reward_slow", "reward_fast", "soups"),
    "10": ("LCGP", "nsw", "cost", "minimum", "conflict_nsw", "refusal"),
    "03": ("NG-CVaR-SI-v2", "cvar5", "episode_cost", "clean_return", "cost_rate"),
    "05": ("A-DOS-v2", "utility", "premature", "auc", "dual_gap"),
    "06": ("WHI-MEM-v2", "qa", "recall5", "all/0/qa", "all/1.0/qa"),
    "08": ("SN-DR-CR", "sr5", "sr0", "sr1", "sr2", "sr3", "sr4"),
}


def ablation(k):
    return k.startswith(("No-", "w/o ")) or k in (
        "Shared-Drift",
        "Myopic",
        "CVaR-no-Gate",
        "Outcome-Only",
    )


def document(stage, obj):
    target, *columns = SPEC[stage]
    data = obj["means"]
    parts = [
        f"# {obj['direction']} · {obj['split']}",
        obj["status"],
        obj["protocol"],
        f"Revision {obj['revision']}. Removed components {', '.join(obj['removed']) or 'none'}.",
        "Values are arithmetic means across training or decoding seeds. See [per-seed metrics](results/metrics_v2.json) and the [development history](results/optimization_log_v2.md).",
        "| Method | Seeds | "
        + " | ".join(columns)
        + " |\n|---|---|"
        + "---:|" * len(columns),
    ]
    for name in [target, *sorted(set(data) - {target})]:
        row = data[name]
        parts[-1] += (
            f"\n| {name} | {len(obj['seeds'][name])} | "
            + " | ".join(f"{row[c]:.6f}" for c in columns)
            + " |"
        )
    parts.append(
        "Failed checks on this split include " + ", ".join(obj["failed"]) + "."
        if obj["failed"]
        else "All prespecified component checks passed on this split."
    )
    if obj["split"] == "dev":
        parts.append(
            "The test set remains closed. Development results are exploratory and include model selection."
        )
    else:
        parts.append(
            "The frozen configuration was evaluated once. Statistical comparisons are in the metrics file."
        )
    return "\n\n".join(parts) + "\n"


def render(stage, report, root=ROOT):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    d = root / report["direction"]
    out = d / "results"
    out.mkdir(exist_ok=True, parents=True)
    last = report["dev"][-1]
    rows = report.get("test", last["seeds"])
    split = "test" if "test" in report else "dev"
    target, main, secondary, *_extra = SPEC[stage]
    obj = {
        k: report[k]
        for k in (
            "direction",
            "sources",
            "protocol",
            "status",
            "statistics",
            "freeze",
            "paired_question_sensitivity",
            "validation",
        )
        if k in report
    }
    obj.update(
        split=split,
        seeds=rows,
        means={k: average(v.values()) for k, v in rows.items()},
        revision=last["revision"],
        removed=last["removed"],
        failed=report.get("test_failures", last["failed"]),
    )
    files = []

    def emit(name, data):
        path = out / name
        files.append(path)
        write(path, data)
        return read(path)

    saved = emit("metrics_v2.json", obj)
    means = saved["means"]
    names = [target, *sorted(set(means) - {target})]
    abl = [k for k in names if k == target or ablation(k)]
    emit(
        "ablations_v2.json",
        {
            "split": split,
            "removed": last["removed"],
            "means": {k: means[k] for k in abl},
            "failed": saved["failed"],
        },
    )
    emit(
        "stress_test_v2.json",
        {
            "split": split,
            "means": {
                k: {m: v for m, v in row.items() if m != main}
                for k, row in means.items()
            },
            "stress": report.get("stress", {}),
        },
    )
    emit("v2/series.json", report)
    if stage in ("08", "10"):
        emit(
            "qualitative_examples_v2.json",
            {"split": split, "examples": report["examples"]},
        )
    log = out / "optimization_log_v2.md"
    lines = ["# Development decisions", report["status"]]
    for rev in report["dev"]:
        lines.append(
            f"## Revision {rev['revision']} · removed {', '.join(rev['removed']) or 'none'}"
        )
        lines.append(f"Failed checks {', '.join(rev['failed']) or 'none'}.")
        lines.extend(
            f"- {m} averaged {v[main]:.6f} on {main} and {v[secondary]:.6f} on {secondary}."
            for m, v in rev["means"].items()
        )
    log.write_text("\n\n".join(lines) + "\n")
    dest = d / "REPORT.md"
    dest.write_text(document(stage, saved))
    files.extend([log, dest])
    if document(stage, read(out / "metrics_v2.json")) != dest.read_text():
        raise ValueError("Report mismatch")
    for role, labels, metric in [
        ("main", names, main),
        ("ablation", abl, main),
        ("stress", names, secondary),
    ]:
        fig, ax = plt.subplots(
            figsize=(6.6, 1.5 + 0.32 * len(labels)), layout="constrained"
        )
        for j, k in enumerate(labels):
            vals = [r[metric] for r in rows[k].values()]
            color = "#037D78" if k == target else "#47586E"
            ax.scatter(vals, [j] * len(vals), s=16, c=color, alpha=0.4)
            ax.scatter([means[k][metric]], [j], marker="D", s=32, c=color)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_xlabel(metric + "  ·  diamonds show means, dots show seeds")
        ax.set_title(
            report["direction"] + "   /   " + split + "   /   " + role, loc="left"
        )
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=0.22)
        file = out / f"plot_{role}_v2.png"
        fig.savefig(file, dpi=300)
        plt.close(fig)
        files.append(file)
    return files


def publish_report(stage, report):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("branch", "--show-current") != "12.12_v2":
        raise RuntimeError("Wrong branch")
    if git("diff", "--name-only", "e8ff701", "--", "10_LC_NBA/legacy_rank8"):
        raise RuntimeError("Archive modified")
    files = render(stage, report)
    p = ROOT / "PROVENANCE_v2.md"
    h = hashlib.sha256(
        next(x for x in files if x.name == "metrics_v2.json").read_bytes()
    ).hexdigest()
    direction = report["direction"]
    line = f"- [{direction}]({direction}/REPORT.md) · {report['status']} · metrics SHA-256 `{h}`"
    if line not in p.read_text():
        with p.open("a") as f:
            print("\n" + line, file=f)
    files.append(p)
    if any(f.stat().st_size >= 50_000_000 or f.is_symlink() for f in files):
        raise ValueError("Unsafe output")
    paths = [str(f.relative_to(ROOT)) for f in files]
    git("add", "--", *paths)
    if git("diff", "--cached", "--name-only", "--", *paths):
        git(
            "-c",
            "user.name=Codex",
            "-c",
            "user.email=codex@openai.com",
            "commit",
            "--only",
            "-m",
            f"feat(v2): ICML 2027 real-benchmark & algo redesign for {direction} ({report['status']})",
            "--",
            *paths,
        )
    git("push", "origin", "12.12_v2")
    if git("ls-remote", "origin", "refs/heads/12.12_v2").split()[0] != git(
        "rev-parse", "HEAD"
    ):
        raise RuntimeError("Remote commit unverified")
