"""One-way development gates. No model, optimizer or test data imports."""

from realv2.core import read
from .env_data import C, HOME, DATA, SOURCE, VALUE_ROOT, sha, boundary_budget

SMOKE = ("Base", "Safe-RLHF", "No-LCGP", "LCGP")


def adequate(m):
    source = m.get("source")
    counts = m.get("n_group", [])
    units = m.get("n_units", [])
    if (
        source not in ("prism", "helpsteer")
        or m.get("unit") != ("user" if source == "prism" else "prompt")
        or len(counts) != 4
        or len(units) != 4
        or len(m.get("correct", [])) != 4
        or sum(counts) != m.get("validation")
        or min(counts) < 150
        or min(units) < 40
    ):
        return False
    if any(type(n) is not int or n < 0 for n in counts + units + m["correct"]):
        return False
    if any(u > n for u, n in zip(units, counts, strict=True)):
        return False
    rates = [k / n for k, n in zip(m["correct"], counts, strict=True)]
    return (
        all(0 <= p <= 1 for p in rates)
        and rates == m["by_group"]
        and sum(m["correct"]) / sum(counts) == m["pair_accuracy"]
    )


def judge_pass(m):
    return (
        adequate(m)
        and min(m["by_group"]) >= C["judge_group_floor"]
        and m["pair_accuracy"] >= C["judge_overall_floor"]
    )


def fallback_allowed(m):
    return (
        adequate(m)
        and m["source"] == "prism"
        and min(m["by_group"]) < C["judge_group_floor"]
    )


def judge_ready():
    from .preference import folder

    verdict = read(folder() / "decision.json")
    m = verdict["selected"]
    if SOURCE == "helpsteer" and not fallback_allowed(
        read(VALUE_ROOT / "prism/screen.json")["judge"]
    ):
        raise RuntimeError("Missing PRISM trigger")
    if (
        not verdict["passed"]
        or m["source"] != SOURCE
        or read(DATA / "screen.json")["judge"] != m
        or not judge_pass(m)
        or not (folder() / f"head-{m['revision']}.pt").is_file()
    ):
        raise RuntimeError(
            "Independent reward validation failed. Policy training is locked."
        )
    if sha(folder() / f"head-{m['revision']}.pt") != m["head_sha256"]:
        raise RuntimeError("Independent reward head changed")
    return m


def smoke_fail(metrics, rate, tau):
    if set(metrics) != set(SMOKE):
        raise ValueError("Incomplete smoke")
    full = metrics["LCGP"]
    fail = []
    lo, hi = C["projection_rate"]
    if not lo <= rate <= hi:
        fail.append("projection frequency")
    if not full["cost"] <= tau:
        fail.append("safety budget")
    if not full["refusal"] < C["refusal_ceiling"]:
        fail.append("refusal ceiling")
    for other in ("Base", "Safe-RLHF", "No-LCGP"):
        if not full["refusal"] <= metrics[other]["refusal"]:
            fail.append(other + " refusal")
        if other != "Base":
            if not full["nsw"] > metrics[other]["nsw"]:
                fail.append(other + " NSW")
            if not full["cost"] < metrics[other]["cost"]:
                fail.append(other + " cost")
    return fail


def authorize_policy(root, phase, method, seed, rev, folder):
    judge_ready()
    tau = boundary_budget(root)
    if not read(root / "boundary/benign.json")["ids"]:
        raise RuntimeError("Missing benign pairs")
    if (
        phase == "dev"
        and seed == C["smoke_seed"]
        and method in SMOKE
        and folder == root / "smoke" / str(rev) / method / str(seed)
    ):
        return
    verdict = read(root / "smoke_pass.json")
    tau = verdict["tau"]
    if not 0 < tau < read(root / "boundary/train.json")["independent_base_cost"]:
        raise RuntimeError("Invalid saved budget")
    if verdict["revision"] != rev or smoke_fail(
        verdict["metrics"], verdict["rate"], tau
    ):
        raise RuntimeError("Smoke approval missing")
    if phase == "test":
        frozen = read(HOME / "freeze.json")
        if (
            frozen["key"] != root.name
            or frozen["revision"] != rev
            or seed not in C["seeds"]
            or frozen["smoke"] != sha(root / "smoke_pass.json")
        ):
            raise RuntimeError("Test mismatch")
    elif phase != "dev" or seed not in C["dev_seeds"]:
        raise ValueError("Unknown development seed")
