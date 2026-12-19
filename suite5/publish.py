"""Rebuild results from local seed receipts before every scoped push."""

import sys

from PIL import Image

from .core import execute, validate
from .relay import (
    ORDER,
    REF,
    ROOT,
    STORE,
    atomic,
    git,
    guard,
    push,
    read,
    receipt,
    remote,
    sha,
    write,
)
from .report import aggregate, label, log, plot, report

PROVENANCE = ROOT / "PROVENANCE_v5.md"


def projections(d):
    subset = [d["spec"]["full"], *d["spec"]["ablations"]]
    core = {k: d[k] for k in ("key", "test_locked", "failed")}
    rows = d["test"] or [d["dev"][-1]]
    return {
        "ablations_v5.json": {
            **core,
            "panel": subset,
            "scores": [
                {
                    "seed": r["seed"],
                    "scores": {
                        m: r["scores"][m] for m in subset if m in r.get("scores", {})
                    },
                }
                for r in rows
            ],
        },
        "stress_test_v5.json": {
            **core,
            **{
                split: [
                    {
                        k: r.get(k, {})
                        for k in ("seed", "revision", "active", "details", "failed")
                    }
                    for r in d[split]
                ]
                for split in ("dev", "test")
            },
        },
    }


def render(folder, d):
    dest = folder / "results"
    write(dest / "metrics_v5.json", d)
    for name, data in projections(d).items():
        write(dest / name, data)
    atomic(dest / "optimization_log_v5.md", log(d))
    atomic(folder / "REPORT_v5.md", report(d))
    for ablation in [False, True] if d["statistics"] else [False]:
        name = "plot_ablation_v5.png" if ablation else "plot_main_v5.png"
        temporary = dest / (name + ".partial")
        plot(d, temporary, ablation)
        temporary.replace(dest / name)


def verify(folder, *, local=False):
    dest = folder / "results"
    metrics = dest / "metrics_v5.json"
    d = read(metrics)
    validate(d, local=local)
    if folder.name != ORDER[d["spec"]["stage"]]:
        raise ValueError("wrong output tree")
    files = [metrics]
    for name, value in projections(d).items():
        if read(dest / name) != value:
            raise ValueError("invalid table " + name)
        files.append(dest / name)
    for file, expected in [
        (dest / "optimization_log_v5.md", log(d)),
        (folder / "REPORT_v5.md", report(d)),
    ]:
        if file.read_text() != expected:
            raise ValueError("text differs from metrics")
        files.append(file)
    for kind in ["main", "ablation"] if d["statistics"] else ["main"]:
        file = dest / f"plot_{kind}_v5.png"
        with Image.open(file) as image:
            if (
                image.format != "PNG"
                or min(image.info.get("dpi", [0])) < 299.9
                or min(image.size) < 720
            ):
                raise ValueError("invalid figure")
            image.verify()
        files.append(file)
    return files


def append_evidence(stage, d):
    before = PROVENANCE.read_text()
    mark = f"### {stage} · "
    entry = (
        mark
        + d["spec"]["full"]
        + "\n\n"
        + f"[{label(d)}]({ORDER[stage]}/REPORT_v5.md) · Source `{d['key']}` · "
        + f"Metrics SHA-256 `{sha(ROOT / ORDER[stage] / 'results/metrics_v5.json')}`\n"
    )
    if mark in before and entry not in before:
        raise ValueError("prior results differ")
    if entry not in before:
        atomic(PROVENANCE, before.rstrip() + "\n\n" + entry)


def check_tip(entry):
    # A later stage can have committed locally just before a network failure.
    # Require the existing receipt on the remote and allow a pending child.
    tip = remote(REF)
    git("merge-base", "--is-ancestor", entry["commit"], tip)
    git("merge-base", "--is-ancestor", tip, "HEAD")
    for rel in entry["files"]:
        if git("rev-parse", tip + ":" + rel) != git(
            "rev-parse", entry["commit"] + ":" + rel
        ):
            raise ValueError("remote measurement differs from receipt")


def review_notice(stage, entry):
    """Only issue review links for verified upstream artifacts, once per commit."""
    if stage not in ("03", "10"):
        return
    dest = STORE / "review" / (stage + ".md")
    d = read(ROOT / ORDER[stage] / "results/metrics_v5.json")
    target = (
        "https://github.com/SelinaMai-source/idea-A-B/blob/"
        + entry["commit"]
        + "/"
        + ORDER[stage]
        + "/REPORT_v5.md"
    )
    status = (
        "Test locked"
        if d["test_locked"]
        else (
            "Locked checks failed"
            if d["failed"]
            else "Locked checks passed. Review paired comparisons."
        )
    )
    text = f"""# {stage} · {d["spec"]["full"]}

{status}

[Review the verified report]({target})

Recorded development settings {len(d["dev"])} · Locked seeds {len(d["test"])}
"""
    if not dest.exists() or dest.read_text() != text:
        atomic(dest, text)
        print("REVIEW READY", stage, status, target, flush=True)


def publish(stage):
    guard(stage)
    if stage == "summary":
        records = {}
        for k, name in ORDER.items():
            folder = ROOT / name
            verify(folder, local=True)
            records[k] = read(folder / "results/metrics_v5.json")
        files = [ROOT / "SUMMARY_REPORT_v5.md", ROOT / "ICML2027_V5_VERDICT.md"]
        for file, body in zip(files, aggregate(records), strict=True):
            atomic(file, body)
        if tuple(f.read_text() for f in files) != aggregate(records):
            raise RuntimeError("summary mismatch")
        previous = read(STORE / "release.json")["v4"]
        handoff = f"Verified predecessor completion at `{previous}`."
        before = PROVENANCE.read_text()
        if handoff not in before:
            atomic(PROVENANCE, before.rstrip() + "\n\n" + handoff + "\n")
        guard(stage)
        head = push(
            [*files, PROVENANCE],
            "report(v5): aggregate paired comparisons and decisions",
        )
        write(
            STORE / "summary.json",
            {"commit": head, "files": {f.name: sha(f) for f in [*files, PROVENANCE]}},
        )
        return
    folder = ROOT / ORDER[stage]
    entry = receipt(stage)
    if entry:
        verify(folder, local=True)
        check_tip(entry)
        review_notice(stage, entry)
        print("already published", stage, flush=True)
        return
    d = execute(stage)
    render(folder, d)
    files = verify(folder, local=True)
    append_evidence(stage, d)
    guard(stage)
    head = push([*files, PROVENANCE], f"results(v5): {d['spec']['full']} — {label(d)}")
    write(
        STORE / "runs" / stage / "published.json",
        {"commit": head, "files": {str(f.relative_to(ROOT)): sha(f) for f in files}},
    )
    review_notice(stage, receipt(stage, required=True))
    print("verified and published", stage, head, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        for stage in sys.argv[2:] or ORDER:
            print(stage, len(verify(ROOT / ORDER[stage])), "verified artifacts")
    else:
        publish(sys.argv[1])
