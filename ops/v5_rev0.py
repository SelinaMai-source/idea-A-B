"""Publish the single authorized CERT-RSI development round without changing its source key.

This resource decision was made during the run, after viewing development
observations. It does not grant permission to test or change any score.
"""

import math
import sys

from PIL import Image

from suite5 import core
from suite5 import publish as pub
from suite5 import relay as r

KEY = "9d16ac352c6be2238497"
STAGE = "11"
FULL = "CERT-RSI-v5"
GREEDY = "Greedy Uncertified DGM"
NOTE = (
    "After interim development observations, the experiment owner requested "
    "a stop if revision 0 failed. Revisions 1 and 2 were skipped. "
    "The test split remains locked. This decision was made during development."
)


def run_path():
    return r.STORE / "runs" / STAGE / KEY


def inputs():
    src = core.sources(STAGE)
    if core.source_id(src) != KEY or core.DEV != 17:
        raise RuntimeError(
            "revision stop requires the registered CERT-RSI source and seed"
        )
    return src, core.config(STAGE)


def check_transfer(row, spec):
    details = row["details"]
    n = details["paired_transfer_games"]
    names = [FULL, GREEDY, *spec["ablations"]]
    if (
        n <= 0
        or details["transfer_layout"] != "counter_circuit"
        or details["reserved_families"] != {"pick_cool_then_place_in_recep": n}
        or set(details["history"]) != set(names)
    ):
        raise ValueError("unexpected development split")
    for name in names:
        hist = details["history"][name]
        if [e["round"] for e in hist] != list(range(spec["generations"]["dev"])):
            raise ValueError("incomplete evolution")
        lineage = [[0, 0, 0]]
        for event in hist:
            if "gate" not in event:
                if (
                    event.get("accepted")
                    or event.get("reason") != "no unvisited legal edits"
                ):
                    raise ValueError("missing decision")
                continue
            if (
                event["incumbent"] != lineage[-1]
                or len(event["held_differences"]) != spec["cert_per_round"]
                or event["candidate"] not in event["proposals"]
            ):
                raise ValueError("invalid lineage or paired evidence")
            if event["accepted"]:
                lineage.append(event["candidate"])
        if lineage != details["accepted_programs"][name]:
            raise ValueError("lineage mismatch")
    for name in core.methods(spec):
        for metric in spec["metrics"]:
            a, b = (
                details["transfer"][domain][name][metric]
                for domain in ("alfworld", "overcooked")
            )
            if not (
                0 <= a <= 1
                and 0 <= b <= 1
                and math.isclose(
                    (a + b) / 2, row["scores"][name][metric], abs_tol=1e-10
                )
            ):
                raise ValueError("transfer summary mismatch")


def stopped(row):
    """Rebuild the full stopped result. The ordinary protocol rejects truncated failures."""
    src, spec = inputs()
    failed = core.decide(spec, row, False)
    if (
        row["seed"] != 17
        or row["revision"] != 0
        or row["reason"] != spec["revisions"][0]
        or not failed
        or failed != row["failed"]
        or row.get("blocked")
    ):
        raise ValueError("need a completed, failed revision 0")
    check_transfer(row, spec)
    public = {k: v for k, v in row.items() if k != "units"}
    return core.plain(
        {
            "spec": spec,
            "key": KEY,
            "source": src,
            "dev": [public],
            "test": [],
            "test_locked": True,
            "freeze": None,
            "failed": failed,
            "statistics": core.infer(spec, [public]),
            "early_stop": {
                "after_revision": 0,
                "skipped_revisions": [1, 2],
                "reason": NOTE,
            },
        }
    )


def local_record():
    path = run_path()
    if (
        r.read(path / "source.json") != inputs()[0]
        or (path / "freeze.json").exists()
        or any(path.glob("test*"))
        or any(path.glob("dev-[12].json"))
        or any((path / "dev/17" / str(i)).exists() for i in (1, 2))
    ):
        raise ValueError("incompatible run state")

    def missing(_):
        raise RuntimeError("missing development receipt")

    row = core.run_one(core.Job(STAGE, path, 17, 0, core.config(STAGE)), missing)
    return stopped(row)


def supplement(d):
    details = d["dev"][0]["details"]
    lines = [
        "",
        "## Revision 0 decision",
        "",
        NOTE,
        "",
        (
            "The table tracks the proposal selected for certification in each generation. "
            "Only accepted edits change the program used for transfer."
        ),
        "",
        "| Method | Generation | Incumbent | Selected | Accepted | Domain risk veto |",
        "|---|---:|---|---|---|---|",
    ]
    for name, history in details["history"].items():
        for event in history:
            lines.append(
                f"| {name} | {event['round'] + 1} | {event.get('incumbent', '—')} | "
                f"{event.get('candidate', '—')} | {event['accepted']} | {event.get('blocked_by_domain_risk', '—')} |"
            )
    lines += ["", "### Programs evaluated on development transfer", ""]
    for name in (FULL, GREEDY, *d["spec"]["ablations"]):
        lines.append(f"- {name} used `{details['accepted_programs'][name][-1]}`.")
    lines += [
        "",
        (
            "Route 1 uses a scripted production controller at every kitchen step. "
            "The cooling and counter circuit transfer tasks differ from the earlier certification tasks. "
            "Compare the final programs on these shared tasks. A difference from an earlier generation "
            "can also reflect a change of program or task difficulty."
        ),
        "",
    ]
    return "\n".join(lines)


def verify(stage, local=False):
    folder = r.ROOT / r.ORDER[stage]
    dest = folder / "results"
    metrics = dest / "metrics_v5.json"
    d = r.read(metrics)
    if stage != STAGE or "early_stop" not in d:
        return pub.verify(folder, local=local)
    if d != stopped(d["dev"][0]) or (local and d != local_record()):
        raise ValueError("stopped evidence changed")
    files = [metrics]
    for name, value in pub.projections(d).items():
        if r.read(dest / name) != value:
            raise ValueError("invalid table")
        files.append(dest / name)
    for file, text in [
        (folder / "REPORT_v5.md", pub.report(d) + supplement(d)),
        (dest / "optimization_log_v5.md", pub.log(d) + "\n" + NOTE + "\n"),
    ]:
        if file.read_text() != text:
            raise ValueError("report drift")
        files.append(file)
    for kind in ("main", "ablation"):
        file = dest / f"plot_{kind}_v5.png"
        with Image.open(file) as im:
            if (
                im.format != "PNG"
                or min(im.info.get("dpi", [0])) < 299.9
                or min(im.size) < 720
            ):
                raise ValueError("invalid figure")
            im.verify()
        files.append(file)
    return files


def finish_11():
    r.guard(STAGE)
    entry = r.receipt(STAGE)
    if entry:
        verify(STAGE, local=True)
        pub.check_tip(entry)
        return
    src, spec = inputs()
    path = run_path()
    index = path / "source.json"
    if not index.exists():
        r.write(index, src)
    if r.read(index) != src:
        raise ValueError("source drift")
    # The overlap worker normally completed this job. If interrupted, resume
    # exactly the same seed and revision via the registered checkpoint engine.
    from suite5.certify import panel

    row = core.run_one(core.Job(STAGE, path, core.DEV, 0, spec), panel)
    if not row["failed"]:
        return pub.publish(STAGE)
    d = local_record()
    r.write(
        path / "decisions.json", [{k: row[k] for k in ("revision", "reason", "failed")}]
    )
    r.write(path / "result.json", d)
    folder = r.ROOT / r.ORDER[STAGE]
    pub.render(folder, d)
    r.atomic(folder / "REPORT_v5.md", pub.report(d) + supplement(d))
    r.atomic(folder / "results/optimization_log_v5.md", pub.log(d) + "\n" + NOTE + "\n")
    files = verify(STAGE, local=True)
    pub.append_evidence(STAGE, d)
    r.guard(STAGE)
    head = r.push(
        [*files, pub.PROVENANCE],
        "results(v5): CERT-RSI revision 0 transfer, stop after failed dev gate",
    )
    r.write(
        path.parent / "published.json",
        {
            "commit": head,
            "files": {str(f.relative_to(r.ROOT)): r.sha(f) for f in files},
        },
    )
    r.receipt(STAGE, required=True)
    url = f"https://github.com/SelinaMai-source/idea-A-B/blob/{head}/{folder.name}/REPORT_v5.md"
    r.atomic(
        r.STORE / "review/11.md",
        f"# 11 · CERT-RSI-v5\n\n[Revision 0 transfer]({url})\n\n{NOTE}\n",
    )
    print("Verified and published 11", head, NOTE, flush=True)


def summary():
    r.guard("summary")
    records = {}
    for k, name in r.ORDER.items():
        verify(k, local=True)
        records[k] = r.read(r.ROOT / name / "results/metrics_v5.json")
    files = [r.ROOT / "SUMMARY_REPORT_v5.md", r.ROOT / "ICML2027_V5_VERDICT.md"]
    for file, body in zip(files, pub.aggregate(records), strict=True):
        r.atomic(file, body)
    if tuple(f.read_text() for f in files) != pub.aggregate(records):
        raise ValueError("aggregate drift")
    handoff = f"Verified predecessor completion at `{r.read(r.STORE / 'release.json')['v4']}`."
    text = pub.PROVENANCE.read_text()
    if handoff not in text:
        r.atomic(pub.PROVENANCE, text.rstrip() + "\n\n" + handoff + "\n")
    files.append(pub.PROVENANCE)
    r.guard("summary")
    head = r.push(files, "report(v5): aggregate paired comparisons and decisions")
    r.write(
        r.STORE / "summary.json",
        {"commit": head, "files": {f.name: r.sha(f) for f in files}},
    )


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "verify":
        for key in sys.argv[2:] or r.ORDER:
            print(key, len(verify(key)), "verified artifacts")
    elif stage == STAGE:
        finish_11()
    elif stage == "summary":
        summary()
    else:
        pub.publish(stage)
