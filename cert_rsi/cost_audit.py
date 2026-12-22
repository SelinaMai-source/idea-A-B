"""Post-hoc seed 17 cost sensitivity, using completed panels only.

Run with python -m cert_rsi.cost_audit. No request broker, search, or model
execution. Neither proposals nor the original decision files are changed.
"""

from collections import Counter
from unittest.mock import patch

from . import audit, policy
from .bench import ACTIVE, RESULTS
from .infer import ENGINE, digest, read, save
from .measure import BASE, CALLS, LIMIT
from .replay import replay
from .search import METHODS

COSTS = (1.25, 3.0)
FULL = "CERT-RSI"


def cached(program, tasks, seed):
    key = digest([ENGINE, CALLS, LIMIT, seed, program["code"], tasks])
    return read(
        audit.HOME / "runs" / str(seed) / "evaluations" / program["id"] / f"{key}.json"
    )


def passed(rows):
    return sum(row["passed"] for row in rows)


def trace(paths, factor):
    def totals(path):
        return {
            "sent_to_cert": sum(r["cert"]["evaluated"] for r in path),
            "accepted": sum(r["accepted"] for r in path),
            "cert_tokens": sum(r["cert_tokens"] for r in path),
            "endpoint": path[-1]["selected"],
        }

    path = paths[FULL]
    reasons = Counter(
        q["reason"]
        for row in path
        for q in row["fit"]["candidates"].values()
        if q["fit_gain"] > 0
    )
    return {
        "cost": factor,
        "positive_fit_reasons": dict(reasons),
        "paths": {name: totals(p) for name, p in paths.items()},
        "decisions": [
            {
                "round": row["round"],
                "incumbent": row["incumbent"],
                "choice": row["choice"],
                "accepted": row["accepted"],
                "reason": row["cert"]["reason"],
            }
            for row in path
        ],
    }


def inspect_pair(arc, k, reference, candidate, roles):
    old, new = (arc.fetch(i, "fit") for i in (reference, candidate))
    gain = passed(new) - passed(old)
    if gain <= 0:
        return None
    checks = {}
    for factor in COSTS:
        with patch.object(policy, "TOKEN_MULTIPLIER", factor):
            check = policy.select(FULL, old, {candidate: new})["candidates"][candidate]
            checks[str(factor)] = check["reason"]
    before, after = policy._pair(old, new)
    stability = policy._cscv(after[0] - before[0])
    left, right = (arc.fetch(i, f"cert-{k - 1}") for i in (reference, candidate))
    test = policy.decide(FULL, left, right, len(arc.archive["rounds"]))
    return {
        "round": k,
        "candidate": candidate,
        "reference": reference,
        "roles": roles,
        "fit_net": gain,
        "token_ratio": sum(r["tokens"] for r in new) / sum(r["tokens"] for r in old),
        "screen": checks,
        "instability": stability["instability"],
        "cert_net": test["wins"] - test["losses"],
        "cert": test,
    }


def run(arc):
    def restricted(ident, part):
        if part == "ood":
            raise ValueError("no transfer outcomes during replay")
        return arc.fetch(ident, part)

    paths = {}
    for factor in COSTS:
        with patch.object(policy, "TOKEN_MULTIPLIER", factor):
            paths[factor] = replay(arc.archive, restricted)
    original = read(arc.path / "decisions.json")
    if original != {"sha256": arc.fingerprint, "paths": paths[1.25]}:
        raise ValueError("registered paths changed")

    # Examine every positive pair only after fixing the deployment paths.
    pairs = []
    candidates = []
    base_checks = []
    for k, batch in enumerate(arc.archive["rounds"], 1):
        refs = {"Base": BASE["id"]}
        for factor, stream in paths.items():
            for name, path in stream.items():
                refs[f"{factor} {name}"] = path[k - 1]["incumbent"]
        for p in batch["candidates"]:
            if not p["valid"]:
                continue
            candidates.append(p["id"])
            part = f"cert-{k - 1}"
            test = policy.decide(
                FULL, arc.fetch(BASE["id"], part), arc.fetch(p["id"], part),
                len(arc.archive["rounds"]),
            )
            base_checks.append(test)
            for ref in sorted(set(refs.values())):
                roles = [name for name, ident in refs.items() if ident == ref]
                pair = inspect_pair(arc, k, ref, p["id"], roles)
                if pair:
                    pairs.append(pair)
    trials = [trace(stream, factor) for factor, stream in paths.items()]
    for trial in trials:
        for row in trial["paths"].values():
            row["ood_passed"] = passed(arc.fetch(row["endpoint"], "ood"))
    pool = {i: passed(arc.fetch(i, "ood")) for i in candidates}
    for row in pairs:
        row["ood_passed"] = pool[row["candidate"]]
    base_score = passed(arc.fetch(BASE["id"], "ood"))
    return {
        "archive_sha256": arc.fingerprint,
        "valid_slots": len(candidates),
        "above_base_slots": sum(pool[i] > base_score for i in candidates),
        "max_peak_vs_base": max((t["evidence"]["peak"] for t in base_checks), default=None),
        "max_wins_vs_base": max((t["wins"] for t in base_checks), default=None),
        "best_candidate_ood": max(pool.values(), default=None),
        "positive_pairs": pairs,
        "trials": trials,
    }


def report(data):
    lines = [
        "# Seed 17 cost sensitivity on frozen MBPP workflows",
        "",
        "This exploratory replay changes only the fit token multiplier. The 1.25× "
        "paths match every saved decision. Both replays use the same ordered "
        "MBPP panels and rejected-candidate memory. HumanEval outcomes are "
        "joined after decisions. No new model calls were made.",
        "",
        "| Searcher | Valid slots | Best valid slot /164 | Cost cap | Positive fit vs incumbent | Sent to cert | Accepted | HumanEval /164 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, entry in data.items():
        best = entry["best_candidate_ood"]
        for trial in entry["trials"]:
            pos = sum(trial["positive_fit_reasons"].values())
            path = trial["paths"][FULL]
            lines.append(
                f"| {name} | {entry['valid_slots']} | {best if best is not None else '—'} "
                f"| {trial['cost']}× | {pos} | {path['sent_to_cert']} "
                f"| {path['accepted']} | {path['ood_passed']} |"
            )
    lines += [
        "",
        "A slot is a proposed edit. Initial programs are excluded from the pool maximum. "
        "The maximum uses observed transfer scores and is descriptive only. "
        "TextGrad emitted no valid edits. Its endpoint is the initial program.",
        "",
        "## Descriptive audit against Base",
        "",
        "The next table includes every valid proposal, including those without "
        "a positive fit gain. Peaks and win counts are separate column maxima. "
        "Neither is used to change the acceptance rule.",
        "",
        "| Searcher | Above Base on HumanEval | Max paired wins /64 | Max peak E |",
        "|---|---:|---:|---:|",
    ]
    for name, entry in data.items():
        peak = entry["max_peak_vs_base"]
        wins = entry["max_wins_vs_base"]
        lines.append(
            f"| {name} | {entry['above_base_slots']} | {wins if wins is not None else '—'} "
            f"| {format(peak, '.4f') if peak is not None else '—'} |"
        )
    lines += [
        "",
        "## All positive fit pairs",
        "",
        "B denotes the fixed Base. Other references are pre-round incumbents of one "
        "or more replay paths. Shared references appear once per proposal. "
        "The [JSON](metrics.json) lists all matching paths, exact risk bounds and "
        "ordered first crossings. A dash in the crossing column means no crossing.",
        "",
        "For diagnosis only, even screened-out edits are evaluated on their own "
        "round's 64 certification tasks. These comparisons cannot be used to "
        "select an edit or claim a new confirmatory result. Screens describe "
        "individual eligibility before ranking and rejection memory.",
    ]
    for name, entry in data.items():
        lines += ["", f"### {name}", ""]
        if not entry["positive_pairs"]:
            lines.append("No positive fit pairs.")
            continue
        lines += [
            "| Round | Edit | Ref | Fit Δ | Tokens × | 1.25× | 3× | Instability | W/L/T | Net | Peak E | Boundary | First crossing | New adverse | OOD /164 |",
            "|---:|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in entry["positive_pairs"]:
            c = row["cert"]
            e = c["evidence"]
            ref = "B" if "Base" in row["roles"] else row["reference"][:8]
            lines.append(
                f"| {row['round']} | {row['candidate'][:8]} | {ref} | +{row['fit_net']} "
                f"| {row['token_ratio']:.3f} | {row['screen']['1.25']} | {row['screen']['3.0']} "
                f"| {row['instability']:.3f} | {c['wins']}/{c['losses']}/{c['ties']} "
                f"| {row['cert_net']:+d} | {e['peak']:.4f} | {e['threshold']:g} "
                f"| {e['first_crossing'] or '—'} | {c['risk_added']} | {row['ood_passed']} |"
            )
    lines += [
        "",
        "## Interpretation",
        "",
        "With an integer fit gain of one, any winning half has gain at least "
        "one. The complementary half therefore ties or loses. Every such split "
        "contributes at least 0.5 instability, so the strict CSCV cutoff excludes "
        "all one-question gains, even under an unlimited token budget.",
        "",
        "E-value peaks depend on the order of discordant outcomes. A net win "
        "count alone does not determine whether the boundary is crossed. "
        "Observed non-crossing alone cannot distinguish low power from a weak effect.",
    ]
    return "\n".join(lines) + "\n"


def main():
    if ACTIVE:
        raise ValueError("MBPP only")
    dest = RESULTS / "seed17" / "cost_sensitivity"
    with patch.object(audit, "evaluate", cached):
        data = {m: run(audit.Archive(m, 17)) for m in METHODS}
    text = report(data)
    save(dest / "metrics.json", data)
    (dest / "REPORT.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
