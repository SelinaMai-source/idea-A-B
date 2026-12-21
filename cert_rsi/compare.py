"""Paired analysis on frozen streams. No proposal or tuning calls."""

from .audit import Archive, change
from .bench import RESULTS
from .bench import WORK as HOME
from .infer import digest, read, save
from .measure import summary
from .replay import replay, replay_null
from .report import fraction
from .search import METHODS
from .statistics import single


def freeze(arc):
    def restricted(ident, part):
        if part == "ood":
            raise ValueError("OOD access denied")
        return arc.fetch(ident, part)

    decisions = replay(arc.archive, restricted)
    lock = {"sha256": arc.fingerprint, "paths": decisions}
    dest = arc.path / "decisions.json"
    if dest.exists() and read(dest) != lock:
        raise RuntimeError("changed decision stream")
    if not dest.exists():
        save(dest, lock)
    return read(dest)["paths"]


def join(arc, paths):
    record = {}
    rows = {}

    def endpoints(ident):
        if ident not in rows:
            rows[ident] = {p: summary(arc.fetch(ident, p)) for p in ("fit", "ood")}
        return rows[ident]

    for name, path in paths.items():
        for r in path:
            r["before"] = endpoints(r["incumbent"])
            r["after"] = endpoints(r["selected"])
            r.update(change(r["before"], r["after"]))
            assert not r["regressive"] or r["accepted"]
        record[name] = {
            "ood": [int(q["passed"]) for q in arc.fetch(path[-1]["selected"], "ood")],
            "regressive": [r["regressive"] for r in path],
            "accepted": [r["accepted"] for r in path],
        }
    return record


def write_report(folder, stats, details, header):
    lo, hi = stats["pooled_ci"]
    lines = [
        f"# {header}",
        "",
        f"Against Original, the four primary searchers have a mean paired transfer difference of {stats['pooled_delta']:+.2%}. The 95% interval is [{lo:+.2%}, {hi:+.2%}]. Resampling unit is the {stats['unit']}. The positive-gain screen {'passed' if stats['passed'] else 'did not pass'}.",
        "",
        "A frozen candidate stream isolates deployment decisions. This comparison cannot estimate changes in subsequent search caused by replacing a parent. Deployment uses fit and its own assigned certification blocks. Transfer is joined after freezing every decision. The original search cost is shared. Added certification tokens charge both sides of the paired comparison even when already cached. The post-search audit is accounted separately in Phase 1.",
        "",
    ]
    for method in METHODS:
        lines += [
            f"## {method}",
            "",
            "| Policy | Transfer | Accepts | Regressions | Per accepted | Per round | Added cert tokens |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for policy, row in stats["scores"][method].items():
            tok = (
                sum(r["cert_tokens"] for r in details[method][policy])
                if details
                else None
            )
            lines.append(
                f"| {policy} | {row['ood']:.2%} | {row['accepted']:g} | {row['regressive']:g} | {fraction(row['regressive_rate'])} | {fraction(row['regressive_per_round'])} | {format(tok, ',') if tok is not None else 'see seed reports'} |"
            )
        c = stats["comparisons"][method]
        lines += [
            "",
            "| CERT-RSI minus control | Transfer difference | 95% CI | Holm p | Regression count difference | Holm p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for policy, x in c.items():
            a, b = x["ood_ci"]
            lines.append(
                f"| {policy} | {x['ood_delta']:+.2%} | [{a:+.2%}, {b:+.2%}] | {x['ood_p_holm']:.4g} | {x['regressive_delta']:+g} | {x['regressive_p_holm']:.4g} |"
            )
        beats = all(x["ood_delta"] > 0 for x in c.values())
        lines += [
            "",
            f"Strictly above all five controls on transfer? {'Yes' if beats else 'No'}. An undefined acceptance-conditional regression rate is marked with a dash.",
            "",
        ]
    lines += [
        "## Inference",
        "",
        *["- " + s for s in stats["notes"]],
        "",
        "The [data file](metrics.json) contains unadjusted and adjusted statistics. Each single-seed record includes a conditional sign-swap diagnostic on the earliest scheduled certification pair if one exists. It holds the edit fixed and cannot estimate a population error rate for adaptive search.",
        "",
    ]
    (folder / "REPORT.md").write_text("\n".join(lines))


def compare(seed=17, benchmark="MBPP-HumanEval"):
    root = RESULTS / f"seed{seed}"
    panel = read(root / "phase1/metrics.json")
    if not panel["complete"] or set(panel["methods"]) != set(METHODS) | {"Base"}:
        raise RuntimeError("Phase 1 incomplete")
    arcs = {name: Archive(name, seed) for name in METHODS}
    for name, arc in arcs.items():
        if panel["methods"][name]["archive_sha256"] != arc.fingerprint:
            raise RuntimeError("unmatched proposal stream")
    paths = {name: freeze(a) for name, a in arcs.items()}
    lock = digest(paths)
    checks = {
        name: replay_null(paths[name], a.fetch, seed=seed) for name, a in arcs.items()
    }
    ids = None
    data = {}
    for name, a in arcs.items():
        data[name] = join(a, paths[name])
        endpoint = paths[name]["Original"][-1]
        order = [r["task_id"] for r in a.fetch(endpoint["selected"], "ood")]
        if ids is not None and ids != order:
            raise ValueError("mismatched OOD pairing")
        ids = order
        if benchmark == "MBPP-HumanEval" and len(ids) != 164:
            raise ValueError("incomplete transfer")
        assert endpoint["after"] == panel["methods"][name]["curve"][-1]
    stats = single(data, seed=seed)
    gate = {
        "seed": seed,
        "benchmark": benchmark,
        "complete": True,
        "methods": list(METHODS),
        "passed": stats["passed"],
        "pooled_delta": stats["pooled_delta"],
        "pooled_ci": stats["pooled_ci"],
        "rule": stats["rule"],
        "decision_sha256": lock,
    }
    folder = root / "phase2"
    save(
        folder / "metrics.json",
        {
            "gate": gate,
            "statistics": stats,
            "paired": data,
            "task_ids": ids,
            "paths": paths,
            "null_audit": checks,
        },
    )
    write_report(folder, stats, paths, f"{benchmark} · stage 2 · seed {seed}")
    save(HOME / "runs" / str(seed) / "net_gain.json", gate)
    print("gate", gate, flush=True)
    return data


if __name__ == "__main__":
    import sys

    compare(int(sys.argv[1]))
