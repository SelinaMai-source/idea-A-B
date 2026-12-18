"""Deterministic reports, local JSON receipts and verified stage publication."""

import sys

import numpy as np
from PIL import Image

from realv2.inference import holm

from .core import BASE, DIRS, ROOT, hashfile, read, run_stage, write
from .handoff import INTERIM, push, require


def verdict(r):
    if r["test_locked"]:
        return (
            "Prerequisite failed, test locked"
            if r["dev"][-1].get("blocked")
            else "Development failed, test locked"
        )
    return "Test criteria failed" if r["failed"] else "Test criteria met"


def render(d):
    spec = d["spec"]
    rows = d["test"] or [d["dev"][-1]]
    sections = [
        "# " + spec["full"],
        "**" + verdict(d) + "**",
        spec["protocol"],
        "Displayed seeds are " + ", ".join(str(r["seed"]) for r in rows) + ".",
    ]
    if d["test_locked"]:
        sections.append(
            "This is an exploratory development record. Training-seed variability and adjusted test comparisons are unavailable."
        )
    else:
        sections.append(
            "The table reports arithmetic means and sample standard deviations. Differences subtract the strongest non-ablation comparator. Holm adjustment covers all method comparisons across metrics. Intervals are pointwise."
            + (
                " Task or user clusters are paired across methods after averaging training seeds. The bootstrap uses 10,000 draws and p-values use paired sign permutations."
                if len(rows) == 3
                else " Paired t intervals and tests operate on matched training seeds. Exact sign-flip results appear in the numerical record."
            )
        )
    stats = d["statistics"]
    if stats:
        lines = [
            "| Policy | " + " | ".join(stats) + " |",
            "|---|" + "---:|" * len(stats),
        ]
        for name in rows[0]["scores"]:
            cells = []
            for item in stats.values():
                value = item["means"][name]
                cells.append(
                    f"{value['mean']:.6f}"
                    + (f" ± {value['sd']:.6f}" if value["sd"] is not None else "")
                )
            lines.append("| " + name + " | " + " | ".join(cells) + " |")
        sections.extend(["## Evaluation", "\n".join(lines)])
        if d["test"]:
            lines = [
                "| Metric | Reference | Difference | 95% interval | Holm p |",
                "|---|---|---:|---:|---:|",
            ]
            for k, item in stats.items():
                m = item["best"]
                test = item["contrasts"][m]
                lines.append(
                    f"| {k} | {m} | {test['difference']:+.5f} | [{test['ci95'][0]:+.5f}, {test['ci95'][1]:+.5f}] | {test['holm_p']:.5f} |"
                )
            sections.append("\n".join(lines))
    else:
        sections.append(
            "## Prerequisite audit\n\n```json\n"
            + __import__("json").dumps(rows[0]["details"], indent=2)
            + "\n```"
        )
    if stats:
        mechanisms = ["| Mechanism | Active seeds |", "|---|---:|"]
        for item in spec["mechanisms"]:
            count = sum(bool(row["active"][item]) for row in rows)
            mechanisms.append(f"| {item} | {count}/{len(rows)} |")
        sections += ["## Mechanism checks", "\n".join(mechanisms)]
        if spec["stage"] == "05" and "paired" in rows[0]["details"]:
            lines = [
                "| Policy | Paired games | Triggers | Action changes | Changes during blockage |",
                "|---|---:|---:|---:|---:|",
            ]
            fields = ["pairs", "triggered", "substitutions", "deadlock_substitutions"]
            for name in rows[0]["scores"]:
                records = [row["details"]["paired"][name] for row in rows]
                counts = [str(sum(r[field] for r in records)) for field in fields]
                lines.append("| " + name + " | " + " | ".join(counts) + " |")
            sections += [
                "## Closed-loop interventions across displayed seeds",
                "\n".join(lines),
            ]
        transfer = rows[0]["details"].get("reserved_families")
        if transfer:
            sections.append("## Reserved ALFWorld task families")
            sections.append(
                "The descriptive subset contains "
                + str(transfer["n"])
                + " games from "
                + ", ".join(transfer["families"])
                + "."
            )
            table = ["| Method | " + transfer["metric"] + " |", "|---|---:|"]
            for n in transfer["means"]:
                subset = [
                    row["details"]["reserved_families"]["means"][n] for row in rows
                ]
                table.append(f"| {n} | {np.mean(subset):.6f} |")
            sections.append("\n".join(table))
    sections += [
        "## Acceptance decision",
        "Failed checks include " + ", ".join(d["failed"]) + "."
        if d["failed"]
        else "All specified checks passed.",
        "[Metrics](results/metrics_v4.json) · [Development decisions](results/optimization_log_v4.md) · [Ablations](results/ablations_v4.json) · [Condition details](results/stress_test_v4.json)",
    ]
    sections.extend("![Evaluation](results/" + p + ")" for p in d["figures"])
    return "\n\n".join(sections) + "\n"


def figures(d, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
        }
    )
    spec = d["spec"]
    paths = []

    def finish(fig, k):
        path = folder / f"plot_{k}_v4.png"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.14)
        plt.close(fig)
        paths.append(path)

    if not d["statistics"]:
        fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
        scores = d["dev"][-1]["details"]["armo_accuracy"]
        ax.bar(list(scores), list(scores.values()), color="#275b78")
        ax.set(ylabel="Accuracy", title="Attribute validation", ylim=(0, 1))
        ax.axhline(spec["armo_min_accuracy"], ls="--", color="#c64725")
        finish(fig, "judge")
        return paths
    for label, methods in [
        ("main", [spec["full"], *spec["controls"], *spec["ablations"]]),
        ("ablation", [spec["full"], *spec["ablations"]]),
    ]:
        n = len(spec["metrics"])
        fig, axes = plt.subplots(
            1,
            n,
            figsize=(2 + 2.75 * n, 1.9 + len(methods) * 0.37),
            sharey=True,
            layout="constrained",
            squeeze=False,
        )
        for ax, (k, v) in zip(axes.flat, d["statistics"].items(), strict=True):
            for i, m in enumerate(methods):
                a = v["means"][m]
                color = (
                    "#007771"
                    if i == 0
                    else "#ae4b2d"
                    if m in spec["ablations"]
                    else "#435e81"
                )
                ax.errorbar(
                    a["mean"], i, xerr=a["sd"], color=color, fmt="o", capsize=3, ms=5
                )
            ax.grid(axis="x", alpha=0.18)
            ax.set(
                title=k.replace("_", " ").capitalize()
                + (" ↑" if spec["metrics"][k] > 0 else " ↓"),
                yticks=range(len(methods)),
                yticklabels=methods,
            )
            ax.locator_params(axis="x", nbins=4)
        axes[0, 0].invert_yaxis()
        fig.suptitle(
            spec["full"]
            + (
                " · single development seed"
                if d["test_locked"]
                else " · locked evaluation"
            ),
            fontsize=12,
        )
        finish(fig, label)
    return paths


def verify(folder):
    d = read(folder / "results/metrics_v4.json")
    for name in ("REPORT.md", "REPORT_v4.md"):
        if (folder / name).read_text() != render(d):
            raise ValueError("report mismatch")
    rows = d["test"] or [d["dev"][-1]]
    for metric, stat in d["statistics"].items():
        for m, r in stat["means"].items():
            sample = [x["scores"][m][metric] for x in rows]
            assert r["mean"] == np.mean(sample)
            if len(sample) > 1:
                assert r["sd"] == np.std(sample, ddof=1)
        for m, t in stat["contrasts"].items():
            assert (
                abs(
                    stat["means"][d["spec"]["full"]]["mean"]
                    - stat["means"][m]["mean"]
                    - t["difference"]
                )
                < 1e-7
            )
    for path in d["figures"]:
        with Image.open(folder / "results" / path) as im:
            assert min(im.info["dpi"]) > 299
            im.verify()
    return d


def reports(d, folder):
    out = folder / "results"
    out.mkdir(parents=True, exist_ok=True)
    files = figures(d, out)
    d["figures"] = [p.name for p in files]
    spec = d["spec"]
    rows = d["test"] or [d["dev"][-1]]
    ab = (
        {
            m: {k: d["statistics"][k]["means"][m]["mean"] for k in spec["gate_metrics"]}
            for m in [spec["full"], *spec["ablations"]]
        }
        if d["statistics"]
        else {}
    )
    for name, body in [
        ("metrics", d),
        (
            "ablations",
            {"means": ab, "full": spec["full"], "test_locked": d["test_locked"]},
        ),
        ("stress_test", [x["details"] for x in rows]),
    ]:
        path = out / f"{name}_v4.json"
        write(path, body)
        files.append(path)
    log = ["# Development decisions"]
    for r in d["dev"]:
        log.extend(
            [
                f"## Revision {r['revision']}",
                r["reason"],
                ", ".join(r["failed"]) or "All checks passed.",
            ]
        )
        for name, values in r["scores"].items():
            log.append(
                name
                + " · "
                + ", ".join(f"{k} {values[k]:.6f}" for k in spec["metrics"])
            )
    for path, text in [
        (out / "optimization_log_v4.md", "\n\n".join(log) + "\n"),
        (folder / "REPORT.md", render(d)),
        (folder / "REPORT_v4.md", render(d)),
    ]:
        path.write_text(text)
        files.append(path)
    verify(folder)
    return files


def summary():
    entries = []
    for s, name in DIRS.items():
        folder = ROOT / name
        if s == "08" and not (folder / "results/metrics_v3.json").exists():
            interim = read(ROOT / INTERIM)
            if interim["status"] != "paused" or interim["test_locked"] is not True:
                raise ValueError("missing v3 outcome or verified pause")
            entries.append(
                (name, "v3", "Paused during development", "sr5", None, None, False)
            )
        elif int(s) < 11:
            old = read(folder / "results/metrics_v3.json")
            primary = old["primary"]
            data = old["stats"].get(primary)
            t = data["paired"].get(data["strongest"]) if data else None
            entries.append(
                (
                    name,
                    "v3",
                    old["status"],
                    primary,
                    t,
                    old["ablation_pass"] if data else None,
                    bool(old["test"]) and not old["test_failures"],
                )
            )
        d = verify(folder)
        p = d["spec"]["primary"]
        info = d["statistics"].get(p)
        t = info["contrasts"].get(info["best"]) if info else None
        passed = not any("exceeds full" in x for x in d["failed"]) if info else None
        entries.append(
            (
                name,
                "v4",
                verdict(d),
                p,
                t,
                passed,
                not d["test_locked"] and not d["failed"],
            )
        )
    adjusted = (
        iter(holm([x[4]["p"] for x in entries if x[4]]))
        if any(x[4] for x in entries)
        else iter([])
    )
    lines = [
        "| Study | Version | Status | Metric | Difference | Within-study Holm p | Across-study Holm p | Ablations |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    eligible = []
    for name, v, status, metric, t, passed, ok in entries:
        value = "— | — | —"
        if t:
            p = next(adjusted)
            value = f"{t['difference']:+.6f} | {t['holm_p']:.6f} | {p:.6f}"
            if ok and passed and max(p, t["holm_p"]) < 0.05 and t["difference"] > 0:
                eligible.append((max(p, t["holm_p"]), name, v))
        ab = "unavailable" if passed is None else "pass" if passed else "fail"
        report = (
            INTERIM
            if status == "Paused during development"
            else f"{name}/REPORT_{v}.md"
        )
        lines.append(
            f"| [{name}]({report}) | {v} | {status} | {metric} | {value} | {ab} |"
        )
    table = "\n".join(lines) + "\n"
    text = "Within-study adjustment includes all prespecified contrasts. Across-study adjustment includes the primary reference comparison for each completed locked evaluation. Methods and task panels differ across versions. Differences are within-study comparisons, so direct cross-version effect sizes are unavailable."
    candidates = (
        "\n".join(
            f"{i}. {name} · {v}"
            for i, (_, name, v) in enumerate(sorted(eligible)[:3], 1)
        )
        or "No study qualified for recommendation."
    )
    files = [ROOT / "SUMMARY_REPORT_v4.md", ROOT / "ICML2027_MASTER_RANKING.md"]
    files[0].write_text("# Evaluation summary\n\n" + text + "\n\n" + table)
    files[1].write_text(
        "# Manuscript candidates\n\nEligibility requires the locked evaluation, active mechanisms, successful ablations and a positive primary contrast with both adjusted p-values below 0.05. At most three eligible studies are listed by the larger adjusted p-value. Scientific review remains necessary.\n\n"
        + candidates
        + "\n\n"
        + text
        + "\n\n"
        + table
    )
    push(
        files + [ROOT / "PROVENANCE_v4.md"],
        "results(v4): compare completed evaluations and record manuscript eligibility",
    )


def publish(stage):
    require(stage)
    if stage == "summary":
        return summary()
    folder = ROOT / DIRS[stage]
    receipt = BASE / "runs" / stage / "published.json"
    if receipt.exists():
        from .handoff import git

        meta = read(receipt)
        git("merge-base", "--is-ancestor", meta["commit"], "HEAD")
        if hashfile(folder / "results/metrics_v4.json") != meta["sha256"]:
            raise ValueError("publication drift")
        verify(folder)
        print("already published", stage, meta["commit"], flush=True)
        return
    d = run_stage(stage)
    files = reports(d, folder)
    sha = hashfile(folder / "results/metrics_v4.json")
    p = ROOT / "PROVENANCE_v4.md"
    entry = f"\n## {folder.name} · {d['key']}\n\n[Verified report]({folder.name}/REPORT_v4.md) · SHA-256 `{sha}`.\n"
    if entry not in p.read_text():
        p.write_text(p.read_text() + entry)
    head = push(
        files + [p],
        f"results(v4): verify {folder.name} decision and publish official outcomes",
    )
    write(
        BASE / "runs" / stage / "published.json",
        {"commit": head, "sha256": sha, "key": d["key"]},
    )
    print("published", stage, head, flush=True)


if __name__ == "__main__":
    publish(sys.argv[1])
