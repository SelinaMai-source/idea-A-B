"""Simulation on aggregate frequencies from the frozen MBPP cache. No model calls."""

import argparse
from collections import Counter
from unittest.mock import patch

import numpy as np

from . import audit, policy
from .bench import ACTIVE, RESULTS
from .cost_audit import cached
from .infer import digest, read, save
from .measure import BASE
from .power_design import BLOCK, PLANS, POOL, ROUNDS, decide, exact_cross, panels
from .power_fit import BOOTSTRAP_CUTOFF, bootstrap_table
from .search import METHODS

SEED = 20261222
SINGLES = 100_000
FAMILIES = 30_000
DELTAS = (0, 3, 4, 5, 6, 7, 8)
OUT = RESULTS / "seed17" / "power_study"


def calibrate():
    slots = []
    archives = {}
    tasks = {}
    with patch.object(audit, "evaluate", cached):
        for name in METHODS:
            arc = audit.Archive(name)
            archives[name] = arc.fingerprint
            for k, batch in enumerate(arc.archive["rounds"]):
                for p in batch["candidates"]:
                    if not p["valid"]:
                        continue
                    row = {"method": name, "id": p["id"], "round": k + 1}
                    for part in ("fit", f"cert-{k}"):
                        left, right = (arc.fetch(i, part) for i in (BASE["id"], p["id"]))
                        ids = tuple(r["task_id"] for r in left)
                        if tasks.setdefault(part, ids) != ids:
                            raise ValueError("benchmark manifest drift")
                        a, b = policy._pair(left, right)
                        delta, added = b[0] - a[0], b[1] > a[1]
                        if np.any(added & (delta > 0)):
                            raise ValueError("adverse win")
                        w, loss = int(sum(delta > 0)), int(sum(delta < 0))
                        if part == "fit":
                            score = float(bootstrap_table(len(ids))[w, loss])
                            row.update(
                                fit_net=w - loss,
                                cscv=w > loss and policy._cscv(delta)["instability"] < 0.5,
                                bootstrap=w > loss and score >= BOOTSTRAP_CUTOFF,
                                bootstrap_score=score,
                            )
                        else:
                            row.update(
                                w=w, loss=loss, added=int(added.sum()),
                                adverse_loss=int(sum(added & (delta < 0))),
                            )
                    slots.append(row)
    unique = set().union(*tasks.values())
    if len(unique) != POOL + 24 or len(slots) != 89 or len(tasks) != 11:
        raise ValueError("incomplete or overlapping calibration panels")

    def summarize(rows):
        n = len(rows) * BLOCK
        totals = {s: sum(r[s] for r in rows) for s in ("w", "loss", "added", "adverse_loss")}
        return {
            "slots": len(rows), "comparisons": n,
            "unique_tasks": len({r["round"] for r in rows}) * BLOCK,
            **totals,
            "d": (totals["w"] + totals["loss"]) / n,
            "risk": totals["added"] / n,
            "risk_given_loss": totals["adverse_loss"] / totals["loss"],
            "observed_delta": (totals["w"] - totals["loss"]) / n,
        }

    by_filter = {}
    for rule in ("cscv", "bootstrap"):
        ok = [s for s in slots if s[rule]]
        by_filter[rule] = {
            "slots": len(ok),
            "method_rounds": len({(s["method"], s["round"]) for s in ok}),
            "one_win_margin": sum(s["fit_net"] == 1 for s in ok),
            "by_method": dict(Counter(s["method"] for s in ok)),
        }
    return {
        "hashes": archives, "programs": len({s["id"] for s in slots}),
        "fit24": by_filter, "all": summarize(slots),
        "positive": summarize([s for s in slots if s["fit_net"] > 0]),
        "slot_counts": slots,
    }


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    mid = p + z**2 / (2 * n)
    radius = z * (p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5
    return [max(0, (mid - radius) / (1 + z**2 / n)), min(1, (mid + radius) / (1 + z**2 / n))]


def first(rng, profile, pp, n):
    """One preselected opportunity at the first spending weight."""
    totals = {p.name: np.zeros(3, dtype=int) for p in PLANS}
    for start in range(0, n, 5000):
        zeros = np.zeros(min(n - start, 5000), dtype=int)
        sample = panels(rng, **profile, delta=zeros + pp / 100)
        for plan in PLANS:
            obs = decide(plan, sample, zeros, zeros, zeros + POOL // BLOCK)
            totals[plan.name] += [a.sum() for a in obs]
    result = {}
    for name, (cross, accepted, blocks) in totals.items():
        result[name] = {
            "cross": float(cross / n), "pass": float(accepted / n),
            "ci": wilson(int(accepted), n), "mean_pairs": float(BLOCK * blocks / n),
        }
    for label, cap, threshold in (("E149", 64, 149), ("eLOND64", 64, 40),
                                   ("eLOND128", 128, 40), ("eLOND192", 192, 40)):
        exact = exact_cross(profile["d"], pp / 100, cap, threshold)
        result[label]["exact_cross"] = exact
        if abs(result[label]["cross"] - exact) > 6 * (exact * (1 - exact) / n)**0.5 + 2 / n:
            raise ArithmeticError("MC vs first-hit recursion mismatch")
    return result


def families(rng, profile, pp, n, *, unsafe=False, screened=True):
    """10 opportunities with independent certification streams.

    The same potential streams are used across all plans. Charging consumed
    prefixes has the law of drawing fresh independent pairs from one pool.
    """
    mixed = pp > 0 and not unsafe
    good = np.zeros((n, ROUNDS), dtype=bool)
    if mixed:
        order = rng.random((n, ROUNDS)).argsort(axis=1)
        good = order < 5
    deltas = (good | unsafe) * (pp / 100)
    if screened:
        diff = rng.binomial(BLOCK, profile["d"], size=good.shape)
        w = rng.binomial(diff, (1 + deltas / profile["d"]) / 2)
        eligible = (w > diff - w) & (bootstrap_table(BLOCK)[w, diff - w] >= BOOTSTRAP_CUTOFF)
    else:
        eligible = np.ones_like(good)
    state = {p.name: np.zeros((6, n), dtype=int) for p in PLANS}
    for t in range(ROUNDS):
        idx = np.flatnonzero(eligible[:, t])
        for start in range(0, len(idx), 5000):
            ids = idx[start:start + 5000]
            sample = panels(rng, **profile, delta=deltas[ids, t])
            true = good[ids, t]
            for p in PLANS:
                tested, accepted, spent, false, tested_true, missed = state[p.name]
                _, deploy, blocks = decide(
                    p, sample, tested[ids], accepted[ids], POOL // BLOCK - spent[ids]
                )
                tested[ids] += blocks > 0
                tested_true[ids] += true & (blocks > 0)
                missed[ids] += blocks == 0
                accepted[ids] += deploy
                spent[ids] += blocks
                false[ids] += deploy & ~true
    result = {}
    for name, (tested, accepted, spent, false, tested_true, missed) in state.items():
        if np.any(spent * BLOCK > POOL) or np.any(tested + missed != eligible.sum(1)):
            raise ArithmeticError("shared pool accounting")
        true = accepted - false
        fdp = false / np.maximum(accepted, 1)
        nulls_tested = int(sum(tested - tested_true))
        power = true / 5 if mixed else None
        result[name] = {
            "fdr": float(fdp.mean()), "fdr_mc_se": float(fdp.std(ddof=1) / n**0.5),
            "any_false": float((false > 0).mean()),
            "any_false_ci": wilson(int(sum(false > 0)), n),
            "false_given_tested_null": float(false.sum() / nulls_tested) if nulls_tested else None,
            "true_per_opportunity": float(power.mean()) if mixed else None,
            "power_mc_se": float(power.std(ddof=1) / n**0.5) if mixed else None,
            "true_per_tested_alt": float(true.sum() / tested_true.sum()) if tested_true.sum() else None,
            "mean_true": float(true.mean()), "mean_accepts": float(accepted.mean()),
            "mean_tests": float(tested.mean()), "mean_pairs": float(BLOCK * spent.mean()),
            "mean_eligible_but_unfunded": float(missed.mean()),
            "any_true": float((true > 0).mean()),
        }
    if pp == 0:
        for cap in (128, 192):
            if result[f"Spend{cap}"]["any_false"] != result[f"eLOND{cap}"]["any_false"]:
                raise ArithmeticError("spending cannot differ before first discovery")
    return result


def main():
    if ACTIVE:
        raise RuntimeError("MBPP only")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-public", action="store_true",
                        help="Reproduce the simulation using only the published calibration.")
    args = parser.parse_args()
    if args.verify_public:
        saved = read(OUT / "metrics.json")
        cal = saved["calibration"]
    else:
        cal = calibrate()
    pos, all_rows = cal["positive"], cal["all"]
    keys = ("d", "risk", "risk_given_loss")
    profiles = {
        "positive": {k: pos[k] for k in keys},
        "higher_discordance": {k: all_rows[k] if k == "d" else pos[k] for k in keys},
        "all": {k: all_rows[k] for k in keys},
    }
    result = {
        "calibration": cal, "profiles": profiles, "seed": SEED,
        "replications": {"first": SINGLES, "family": FAMILIES},
        "first": {}, "families": {},
    }
    for j, (label, model) in enumerate(profiles.items()):
        print("first", label, flush=True)
        result["first"][label] = {
            str(pp): first(np.random.default_rng([SEED, 1, j, pp]), model, pp, SINGLES)
            for pp in DELTAS
        }
    for j, (label, model) in enumerate(profiles.items()):
        for pp in (0, 3, 5, 8):
            print("family", label, pp, flush=True)
            result["families"][f"{label}-{pp}"] = families(
                np.random.default_rng([SEED, 2, j, pp]), model, pp, FAMILIES
            )
    result["families"]["unscreened-null"] = families(
        np.random.default_rng([SEED, 3]), profiles["positive"], 0, FAMILIES, screened=False
    )
    result["families"]["unsafe-boundary"] = families(
        np.random.default_rng([SEED, 4]), {**profiles["positive"], "risk": 0.10},
        8, FAMILIES, unsafe=True,
    )
    result["fingerprint"] = digest(result)
    if args.verify_public:
        if saved != result:
            raise ArithmeticError("published simulation differs")
    else:
        save(OUT / "metrics.json", result)
    print("complete", result["fingerprint"], flush=True)


if __name__ == "__main__":
    main()
