"""Separate evidence of improvement over uniform from an optimality claim."""

import csv
from itertools import product
from unittest.mock import patch

import numpy as np

import psr.core_v5.selection as old
from .common import C, OUT, write


def paired_decisions(candidates, trials, ids, *, rule="exploratory"):
    looks = C["r0_candidate_looks"]
    unique = []
    for label, w in candidates:
        if not any(np.allclose(w, prev, atol=1e-10, rtol=0) for _, prev in unique):
            unique.append((label, np.asarray(w)))
    fallback = unique[0]
    if len(unique) == 1:
        return fallback[1], {
            "chosen": fallback[0],
            "reason": "identical mixtures",
            "episodes": {},
        }
    alpha = old.C["alpha_total"] / (len(looks) * (len(unique) - 1))
    tol = old.C["selection_tolerance"]
    rows = {label: [] for label, _ in unique}
    evidence, viable = [], list(range(len(unique)))
    stop = None
    best = (0, "no candidate clears the fallback rule")
    cursor = 0
    try:
        states = [trials.branch(w) for _, w in unique]
        for count in looks:
            block = ids[cursor : cursor + count]
            if len(block) != count:
                raise ValueError(
                    "Insufficient distinct probe resets for the frozen looks"
                )
            cursor += count
            for i in viable:
                rows[unique[i][0]].extend(trials.episodes(states[i], block))
            with trials.ledger.time("response_scoring"):
                base = old.outcomes(rows[fallback[0]])
                stats = []
                for i in viable[1:]:
                    other = old.outcomes(rows[unique[i][0]])
                    if other.keys() != base.keys():
                        raise ValueError(
                            "Paired look must have exactly matched task-reset keys"
                        )
                    diff = old.paired(other, base)
                    bound = old.bounded_interval(diff, alpha)
                    qualifies = (
                        bound[0] > tol
                        if rule == "baseline_bound"
                        else diff.sum() >= 2 and diff.mean() > tol
                    )
                    stats.append(
                        {
                            "i": i,
                            "n": len(diff),
                            "delta": float(diff.mean()),
                            "net_wins": int(diff.sum()),
                            "ci": bound,
                            "passes": bool(qualifies),
                        }
                    )
                evidence.append({"ids": block, "stats": stats})
                passing = [s for s in stats if s["passes"]]
                if passing:
                    # Tied challengers are ordered by declared proposal index.
                    lead = max(passing, key=lambda s: (s["delta"], -s["i"]))
                    best = (lead["i"], rule)
                    break
                # A contender whose valid upper bound is below the required
                # effect can no longer justify an additional rollout.
                viable = [0, *[s["i"] for s in stats if s["ci"][1] >= tol]]
                if len(viable) == 1:
                    break
    except TimeoutError as exc:
        stop = str(exc)
        best = (0, "probe budget expired before an admissible completed look")
    selected = unique[best[0]]
    return selected[1], {
        "chosen": selected[0],
        "reason": best[1],
        "rule": rule,
        "timeout": stop,
        "looks": evidence,
        "candidate_mixtures": {k: v.tolist() for k, v in unique},
        "episodes": rows,
    }


def finite_update(trials, prior, ids):
    k = C["r0_response_resets_per_task"]
    aioli, response = old.aioli_success(trials, prior, ids[:k])
    dmil, influence = old.datamil_group_meta(trials)
    alternatives = [
        (f"alternative_{i+1}", w) for i, w in enumerate(old.C["alternatives"])
    ]
    proposals = [
        ("uniform", trials.uniform),
        ("aioli_actual", aioli),
        ("datamil_actual", dmil),
        *alternatives,
    ]
    w, info = paired_decisions(proposals, trials, ids[k:])
    info.update(aioli=response, datamil=influence)
    return w, info, aioli


class TestTrials:
    uniform = np.full(3, 1 / 3)

    def __init__(self, winning, deadline_case=False):
        self.winners = winning
        self.deadline_case = deadline_case
        self.ledger = old.Ledger(60)

    def branch(self, mixture):
        return np.asarray(mixture)

    def episodes(self, state, ids):
        if self.deadline_case:
            raise TimeoutError("synthetic probe budget exhausted")
        win = any(np.array_equal(state, w) for w in self.winners)
        return [
            {"task": t, "reset_id": j, "success": int(win)}
            for t in ("a", "b", "c")
            for j in ids
        ]


def decision_checks(run_id):
    recs = []
    first, second = np.eye(3)[:2]
    uniform = TestTrials.uniform
    ids = list(range(15))
    for case, winners, limit in (
        ("unique_perfect", [first], False),
        ("two_tied_perfect", [first, second], False),
        ("identical", [], False),
        ("budget_expired", [], True),
    ):
        w1, w2 = (uniform, uniform) if case == "identical" else (first, second)
        with (
            patch.object(old, "aioli_success", return_value=(w1, {})),
            patch.object(old, "datamil_group_meta", return_value=(w2, {})),
        ):
            with patch.dict(old.C, {"alternatives": []}):
                try:
                    weights, info, _ = old.finite_selector(
                        TestTrials(winners, limit), uniform, ids
                    )
                    before = {
                        "chosen": info["chosen"],
                        "weights": weights.tolist(),
                        "looks": info.get("looks", []),
                    }
                except TimeoutError as exc:
                    before = {"abort": str(exc)}
        candidates = [("uniform", uniform), ("aioli", w1), ("datamil", w2)]
        weights, new = paired_decisions(candidates, TestTrials(winners, limit), ids)
        expected = "aioli" if winners else "uniform"
        assert new["chosen"] == expected
        with patch.dict(C, {"r0_candidate_looks": [2, 2, 4]}):
            _, bound_case = paired_decisions(
                candidates, TestTrials(winners, limit), ids, rule="baseline_bound"
            )
        assert bound_case["chosen"] == expected
        if case == "two_tied_perfect":
            assert before["chosen"] == "uniform"
        if case == "unique_perfect":
            assert before["chosen"] == "aioli_success_adapted"
        new.pop("episodes", None)
        bound_case.pop("episodes", None)
        recs.append(
            {
                "case": case,
                "core_v5": before,
                "core_v6_development": new,
                "core_v6_baseline_bound": bound_case,
            }
        )
    rows = []
    for n, arms in product((6, 12, 24), (3, 4, 5)):
        alpha = old.C["alpha_total"] / (3 * arms * (arms - 1) / 2)
        new_alpha = old.C["alpha_total"] / (3 * (arms - 1))
        tol = old.C["selection_tolerance"]
        tied_competitor_lower = old.bounded_interval(np.zeros(n), alpha)[0]
        for wins in range(n + 1):
            for losses in range(n - wins + 1):
                d = np.r_[np.ones(wins), -np.ones(losses), np.zeros(n - wins - losses)]
                lo, hi = old.bounded_interval(d, alpha)
                new_lo, new_hi = old.bounded_interval(d, new_alpha)
                rows.append(
                    {
                        "n": n,
                        "candidates_including_uniform": arms,
                        "wins": wins,
                        "losses": losses,
                        "ties": n - wins - losses,
                        "mean": float(d.mean()),
                        "legacy_alpha": alpha,
                        "legacy_lower": lo,
                        "legacy_upper": hi,
                        "legacy_pass_vs_uniform": lo > tol,
                        "legacy_uniform_pass_and_tied_contender_certified": lo > tol
                        and tied_competitor_lower >= -tol,
                        "tied_contender_lower": tied_competitor_lower,
                        "baseline_only_alpha": new_alpha,
                        "new_lower": new_lo,
                        "new_upper": new_hi,
                        "baseline_only_pass": new_lo > tol,
                        "development_rule_pass": wins - losses >= 2 and d.mean() > tol,
                    }
                )
    with (OUT / "bounded_interval_enumeration.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write(
        "decision_rule_checks.json",
        {
            "run_id": run_id,
            "scope": "artificial binary inputs, no robot experiment",
            "tests": recs,
            "enumerated_outcomes": len(rows),
        },
    )
