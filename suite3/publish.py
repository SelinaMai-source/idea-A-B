"""Publish only locally verified, small aggregate files from one finished stage."""

import sys, subprocess, importlib, json, copy, fcntl
import numpy as np
from realv2.inference import holm, paired
from .base import STORE, ROOT, DIRS, MODULE, read, write, directory, hashfile


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def push(paths, message):
    with (STORE / "publish.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if git("branch", "--show-current") != "12.12_v3" or git(
            "diff", "--name-only", "56e04ca", "--", "04_BASC", "06_WHI_MEM"
        ):
            raise RuntimeError("branch or archive changed")
        names = []
        for p in paths:
            if (
                p.is_symlink()
                or not p.is_file()
                or p.stat().st_size >= 50_000_000
                or p.suffix not in (".md", ".json", ".png", ".py", ".csv")
            ):
                raise ValueError(p)
            names.append(str(p.relative_to(ROOT)))
        git("add", "--", *names)
        git("diff", "--cached", "--check", "--", *names)
        if git("diff", "--cached", "--name-only", "--", *names):
            git(
                "-c",
                "user.name=Codex",
                "-c",
                "user.email=codex@openai.com",
                "commit",
                "--only",
                "-m",
                message,
                "--",
                *names,
            )
        head = git("rev-parse", "HEAD")
        git("push", "origin", "HEAD:refs/heads/12.12_v3")
        if git("ls-remote", "origin", "refs/heads/12.12_v3").split()[0] != head:
            raise RuntimeError("unconfirmed push")
        return head


def cluster(a, b, groups):
    # Align training seeds first. Resample whole users or tasks with all their prompts.
    x = np.asarray(a, float) - np.asarray(b, float)
    if x.ndim != 2 or x.shape[1] != len(groups):
        raise ValueError("unaligned")
    d = x.mean(0)
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=d)
    if len(sums) < 2:
        raise ValueError("too few independent clusters")
    rng = np.random.default_rng(313)
    samples = []
    extreme = 0
    for _ in range(100):
        i = rng.integers(len(sums), size=(100, len(sums)))
        samples.extend(sums[i].sum(1) / counts[i].sum(1))
        null = rng.choice([-1, 1], size=i.shape) @ sums / len(d)
        extreme += int((abs(null) >= abs(d.mean()) - 1e-12).sum())
    return dict(
        difference=float(d.mean()),
        ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
        p=(1 + extreme) / 10001,
        clusters=len(sums),
        draws=10000,
    )


def stats(r, rows):
    full = r["full"]
    out = {}
    tests = []
    for k, sign in r["metrics"].items():
        vals = {
            m: np.array([a["scores"][m][k] for a in rows]) for m in rows[0]["scores"]
        }
        if not vals:
            continue
        controls = [m for m in vals if m not in [full, *r["ablations"]]]
        best = max(controls, key=lambda m: sign * vals[m].mean())
        d = dict(strongest=best, estimates={}, paired={})
        for m, v in vals.items():
            d["estimates"][m] = dict(
                mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(rows) > 1 else None
            )
            if m == full or len(rows) == 1:
                continue
            if r["stage"] in ("10", "08"):
                blocks = [row["clusters"][k] for row in rows]
                if any(b["ids"] != blocks[0]["ids"] for b in blocks):
                    raise ValueError("mispaired")
                t = cluster(
                    [b[full] for b in blocks], [b[m] for b in blocks], blocks[0]["ids"]
                )
                if abs(t["difference"] - (vals[full] - v).mean()) > 1e-6:
                    raise ValueError("estimand mismatch")
            else:
                t = paired(vals[full] - v)
            tests.append(t)
            d["paired"][m] = t
        out[k] = d
    for t, p in zip(tests, holm([t["p"] for t in tests]), strict=True):
        t["holm_p"] = p
    return out


def reduce_rows(seq):
    if isinstance(seq[0], dict):
        return {k: reduce_rows([r[k] for r in seq]) for k in seq[0]}
    return float(np.mean(seq))


def assemble(result, alg):
    r = copy.deepcopy(result)
    rows = r["test"] or [r["dev"][-1]]
    r["stats"] = stats(r, rows)
    r["test_failures"] = None
    if r["test"]:
        keys = ("scores", "cells") if alg.STAGE == "03" else alg.CHECK_FIELDS
        r["test_failures"] = alg.fail(
            {k: reduce_rows([a[k] for a in rows]) for k in keys}
        )
    for x in r["test"] + r["dev"]:
        x.pop("clusters", None)
    if r["locked"]:
        r["status"] = (
            "Prerequisite failed, test locked"
            if rows[-1].get("blocked")
            else "Development failed, test locked"
        )
    else:
        r["status"] = "Test gates failed" if r["test_failures"] else "Test gates passed"
    r["ablation_pass"] = False
    if r["stats"]:
        r["ablation_pass"] = all(
            sign
            * (
                r["stats"][k]["estimates"][r["full"]]["mean"]
                - r["stats"][k]["estimates"][m]["mean"]
            )
            > 0
            for m in r["ablations"]
            for k, sign in r["metrics"].items()
            if k in getattr(alg, "ABL_METRICS", [r["primary"]])
        )
    return r


def figures(r, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    files = []

    def finish(fig, n):
        p = folder / f"plot_{n}_v3.png"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.16)
        plt.close(fig)
        files.append(p)

    rows = r["test"] or [r["dev"][-1]]
    if not r["stats"]:
        fig, ax = plt.subplots(figsize=(6.6, 3.4), layout="constrained")
        judge = rows[0]["diagnostics"]["armo_accuracy"]
        ax.bar(list(judge), list(judge.values()), color="#315e85")
        ax.axhline(0.75, color="#ad4827", ls="--")
        ax.set(ylim=(0, 1), title="ArmoRM held-out pair accuracy", ylabel="Accuracy")
        finish(fig, "judge")
        return files
    scores = r["stats"]
    names = list(rows[0]["scores"])
    color = {
        m: (
            "#067762"
            if m == r["full"]
            else "#ac542e"
            if m in r["ablations"]
            else "#426589"
        )
        for m in names
    }
    for key, methods in [("main", names), ("ablation", [r["full"], *r["ablations"]])]:
        fig, axes = plt.subplots(
            1,
            len(scores),
            figsize=(3.2 * len(scores) + 1.5, 2 + len(methods) * 0.32),
            sharey=True,
            layout="constrained",
            squeeze=False,
        )
        for ax, (metric, record) in zip(axes.flat, scores.items(), strict=True):
            for i, m in enumerate(methods):
                x = record["estimates"][m]
                ax.errorbar(
                    x["mean"], i, xerr=x["sd"], color=color[m], fmt="o", capsize=3, ms=5
                )
            ax.set(
                yticks=range(len(methods)),
                yticklabels=methods,
                title=metric.replace("_", " ").capitalize()
                + (" ↑" if r["metrics"][metric] > 0 else " ↓"),
            )
            ax.grid(axis="x", alpha=0.2)
            if metric == "episode_cost":
                ax.axvline(25, color="#ad4827", ls="--")
        axes[0, 0].invert_yaxis()
        fig.suptitle(
            (
                "Development · single seed"
                if r["locked"]
                else "Locked evaluation · mean ± seed SD"
            ),
            fontsize=11,
        )
        finish(fig, key)
    if r["stage"] == "03":
        cells = reduce_rows([a["cells"] for a in rows])
        levels = [
            n
            for n in (0, 20, 30, 40)
            if all(any(c.endswith("/" + str(n)) for c in cells[m]) for m in names)
        ]
        palette = plt.get_cmap("tab10")
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
        for ax, k in zip(axes, scores, strict=True):
            for j, m in enumerate(names):
                ax.plot(
                    levels,
                    [
                        np.mean(
                            [
                                v[k]
                                for c, v in cells[m].items()
                                if c.endswith("/" + str(l))
                            ]
                        )
                        for l in levels
                    ],
                    label=m,
                    marker="o",
                    ms=4,
                    color=palette(j),
                )
            ax.set(
                title=k.replace("_", " ").capitalize(),
                xlabel="Training noise (%)",
                xticks=[0, 20, 30, 40],
            )
            if k == "episode_cost":
                ax.axhline(25, ls="--", color="#888888")
        axes[1].legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=3, frameon=False
        )
        finish(fig, "noise_curve")
        fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
        points = []
        for j, m in enumerate(names):
            x, y = [
                scores[k]["estimates"][m]["mean"]
                for k in ("episode_cost", "clean_return")
            ]
            ax.scatter(x, y, label=m, color=palette(j), s=50)
            points.append((x, y))
        front = [
            (x, y)
            for x, y in sorted(points)
            if not any(u <= x and v >= y and (u < x or v > y) for u, v in points)
        ]
        ax.plot(*zip(*front), ls="--", color="#43645d")
        ax.axvline(25, color="#ad4827", ls=":")
        ax.set(
            xlabel="Mean episode cost",
            ylabel="Clean return",
            title="Observed noisy-condition frontier",
        )
        ax.legend(loc="center left", bbox_to_anchor=(1, 0), frameon=False)
        finish(fig, "pareto")
    if r["stage"] == "05":
        fig, ax = plt.subplots(figsize=(6.7, 4), layout="constrained")
        for m in names:
            curves = np.array([a["frontier"][m] for a in rows])
            ax.plot(np.linspace(0, 1, curves.shape[1]), curves.mean(0), label=m)
        ax.set(
            title="Autonomy and timely intervention",
            xlabel="Allowed benign interruption rate",
            ylabel="Timely intervention rate",
        )
        ax.legend(loc="center left", bbox_to_anchor=(1, 0), frameon=False)
        finish(fig, "pareto")
    if r["stage"] == "08":
        fig, ax = plt.subplots(figsize=(6.7, 4), layout="constrained")
        for m in names:
            ax.plot(
                range(6),
                np.mean([a["rounds"][m] for a in rows], 0),
                label=m,
                marker="o",
            )
        ax.set(title="Closed-loop success", xlabel="Round", ylabel="Task success rate")
        ax.legend(loc="center left", bbox_to_anchor=(1, 0), frameon=False)
        finish(fig, "rounds")
    return files


def history(r):
    lines = ["# Development decisions"]
    for row in r["dev"]:
        lines.extend(
            [
                f"## Seed {row['seed']} · revision {row['revision']}",
                row["reason"],
                f"Failed checks ({len(row['failed'])})",
                ", ".join(row["failed"]) or "None",
            ]
        )
        for m, vals in row["scores"].items():
            lines.append(
                m + " — " + ", ".join(f"{k} {vals[k]:.6f}" for k in r["metrics"])
            )
    return "\n\n".join(lines) + "\n"


def render(r):
    parts = [
        "# " + DIRS[r["stage"]] + " · v3",
        "**" + r["status"] + "**",
        r["protocol"],
    ]
    rows = r["test"] or [r["dev"][-1]]
    parts.append(
        "The displayed seeds are " + ", ".join(str(x["seed"]) for x in rows) + "."
    )
    if r["locked"]:
        parts.append(
            "These observations are exploratory. A single seed cannot estimate training-seed uncertainty. No locked multi-seed test was run."
        )
    else:
        parts.append(
            "Entries give mean ± sample standard deviation. Differences subtract the strongest non-ablation baseline. Holm correction spans all displayed metrics and all method contrasts. Intervals are pointwise."
            + (
                " Cluster intervals use 10,000 paired draws after averaging seeds, with cluster-level sign permutations for p-values."
                if r["stage"] in ["10", "08"]
                else " Paired t intervals and two-sided tests use training seeds as replicates. Exact sign-flip sensitivity appears in the JSON."
            )
        )
    if r["stats"]:
        metrics = r["stats"]
        lines = [
            "| Method | " + " | ".join(metrics) + " |",
            "|---|" + "---:|" * len(metrics),
        ]
        for m in rows[0]["scores"]:
            data = []
            for d in metrics.values():
                v = d["estimates"][m]
                data.append(
                    f"{v['mean']:.6f}"
                    + (f" ± {v['sd']:.6f}" if v["sd"] is not None else "")
                )
            lines.append("| " + m + " | " + " | ".join(data) + " |")
        parts.extend(["## Policy comparison", "\n".join(lines)])
        if r["test"]:
            lines = [
                "| Metric | Strongest baseline | Difference | 95% interval | Holm p |",
                "|---|---|---:|---:|---:|",
            ]
            for k, d in metrics.items():
                m = d["strongest"]
                v = d["paired"][m]
                lines.append(
                    f"| {k} | {m} | {v['difference']:+.6f} | [{v['ci95'][0]:+.6f}, {v['ci95'][1]:+.6f}] | {v['holm_p']:.5f} |"
                )
            parts.append("\n".join(lines))
        if r["stage"] == "03":
            cells = reduce_rows([a["cells"] for a in rows])
            lines = [
                "| Environment / noise | Method | CVaR | Return | Cost | Gate rate | Masked harmful samples |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
            for c in cells[r["full"]]:
                for m, d in cells.items():
                    v = d[c]
                    lines.append(
                        f"| {c} | {m} | {v['cvar5']:.4f} | {v['clean_return']:.4f} | {v['episode_cost']:.4f} | {v['gate_rate']:.2%} | {v['masked_harm']:.0f} |"
                    )
            parts += ["## All conditions", "\n".join(lines)]
    if "diagnostics" in rows[0]:
        parts += [
            "## Diagnostics",
            "```json\n"
            + json.dumps([x["diagnostics"] for x in rows], indent=2)
            + "\n```",
        ]
    failures = r["dev"][-1]["failed"] if r["locked"] else r["test_failures"]
    parts += [
        "## Decision",
        f"{len(failures)} checks failed. "
        + (", ".join(failures[:12]) if failures else "All specified checks passed.")
        + (" …" if len(failures) > 12 else ""),
        "[Numerical record](results/metrics_v3.json) · [Development log](results/optimization_log_v3.md) · [Stress tests](results/stress_test_v3.json) · [Ablations](results/ablations_v3.json)",
    ]
    parts.extend(f"![{f}](results/{f})" for f in r["figures"])
    return "\n\n".join(parts) + "\n"


def verify(folder):
    r = read(folder / "results/metrics_v3.json")
    for name in ["REPORT.md", "REPORT_v3.md"]:
        if (folder / name).read_text() != render(r):
            raise ValueError("report and metrics disagree")
    rows = r["test"] or [r["dev"][-1]]
    for metric, s in r["stats"].items():
        for m, v in s["estimates"].items():
            values = [a["scores"][m][metric] for a in rows]
            assert v["mean"] == np.mean(values)
            if len(rows) > 1:
                assert v["sd"] == np.std(values, ddof=1)
        for m, t in s["paired"].items():
            assert (
                abs(
                    t["difference"]
                    - (s["estimates"][r["full"]]["mean"] - s["estimates"][m]["mean"])
                )
                < 1e-6
            )
    from PIL import Image

    for f in r["figures"]:
        with Image.open(folder / "results" / f) as im:
            assert min(im.info["dpi"]) > 299
            im.verify()
    return r


def materialize(result, alg, folder):
    r = assemble(result, alg)
    out = folder / "results"
    out.mkdir(parents=True, exist_ok=True)
    files = figures(r, out)
    r["figures"] = [p.name for p in files]
    rows = r["test"] or [r["dev"][-1]]
    extra = {
        "ablations": dict(
            evaluated=bool(r["stats"]),
            methods=r["ablations"],
            scores=[
                {
                    k: v
                    for k, v in a["scores"].items()
                    if k in [r["full"], *r["ablations"]]
                }
                for a in rows
            ],
        ),
        "stress_test": dict(
            evaluated=any("stress" in a for a in rows),
            records=[a.get("stress", {}) for a in rows],
        ),
        "metrics": r,
    }
    for name, obj in extra.items():
        f = out / f"{name}_v3.json"
        write(f, obj)
        files.append(f)
    for p, text in [
        (folder / "REPORT.md", render(r)),
        (folder / "REPORT_v3.md", render(r)),
        (out / "optimization_log_v3.md", history(r)),
    ]:
        p.write_text(text)
        files.append(p)
    verify(folder)
    return files


def summary():
    rows = [
        "| Direction | Status | Primary | Difference | Holm p | Primary ablations |",
        "|---|---|---|---:|---:|---|",
    ]
    passed = []
    for stage, name in DIRS.items():
        r = verify(ROOT / name)
        d = r["stats"].get(r["primary"])
        t = d["paired"].get(d["strongest"]) if d else None
        if (
            t
            and not r["test_failures"]
            and r["ablation_pass"]
            and t["holm_p"] < 0.05
            and t["difference"] * r["metrics"][r["primary"]] > 0
        ):
            passed.append((t["holm_p"], name))
        values = f"{t['difference']:+.5f} | {t['holm_p']:.5f}" if t else "— | —"
        ab = ("pass" if r["ablation_pass"] else "fail") if d else "unrun"
        rows.append(
            f"| [{name}]({name}/REPORT_v3.md) | {r['status']} | {r['primary']} | {values} | {ab} |"
        )
    files = [ROOT / "SUMMARY_REPORT_v3.md", ROOT / "ICML2027_FINAL_SELECTION.md"]
    table = "\n".join(rows) + "\n"
    files[0].write_text("# Four-direction results\n\n" + table)
    files[1].write_text(
        "# ICML 2027 selection\n\n"
        + (
            "Eligible for manuscript review in order of adjusted primary p-value — "
            + ", ".join(n for _, n in sorted(passed)[:2])
            + "."
            if passed
            else "No direction met the requirements for a manuscript recommendation."
        )
        + " Eligibility requires all test gates, the ablations and a favorable primary comparison with Holm-adjusted p below 0.05. No publication outcome can be inferred.\n\n"
        + table
    )
    push(
        files + [ROOT / "PROVENANCE_v3.md"],
        "results(v3): publish verified four-study comparison and manuscript decision",
    )


def publish(stage):
    if stage == "summary":
        return summary()
    alg = importlib.import_module("suite3." + MODULE[stage])
    root = directory(stage)
    r = read(root / "result.json")
    folder = ROOT / DIRS[stage]
    files = materialize(r, alg, folder)
    prov = ROOT / "PROVENANCE_v3.md"
    h = hashfile(folder / "results/metrics_v3.json")
    entry = f"\n## {folder.name} · {root.name}\n\n[Verified report]({folder.name}/REPORT_v3.md) · SHA-256 of the metrics file `{h}`.\n"
    if entry not in prov.read_text():
        prov.write_text(prov.read_text() + entry)
    head = push(
        files + [prov],
        f"results(v3): publish verified {folder.name} benchmark and gate decision",
    )
    write(
        root.parent / "published.json",
        dict(key=root.name, commit=head, metrics_sha256=h),
    )
    print("published", stage, head, flush=True)


if __name__ == "__main__":
    publish(sys.argv[1])
