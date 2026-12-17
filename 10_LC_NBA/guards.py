"""One-way development gates. No model, optimizer or test data imports."""

from realv2.core import read
from .env_data import C, HOME, sha, boundary_budget

SMOKE = ("Base", "Safe-RLHF", "No-LCGP", "LCGP")


def judge_pass(m):
    counts = m["n_group"]
    if (
        len(counts) != 4
        or len(m["correct"]) != 4
        or sum(counts) != 499
        or min(counts) <= 0
    ):
        return False
    rates = [k / n for k, n in zip(m["correct"], counts, strict=True)]
    return (
        all(0 <= p <= 1 for p in rates)
        and rates == m["by_group"]
        and min(rates) >= C["judge_group_floor"]
        and sum(m["correct"]) / 499 == m["pair_accuracy"] >= C["judge_overall_floor"]
    )


def judge_ready():
    from .preference import folder

    verdict = read(folder() / "decision.json")
    m = verdict["selected"]
    if (
        not verdict["passed"]
        or not judge_pass(m)
        or not (folder() / f"head-{m['revision']}.pt").is_file()
    ):
        raise RuntimeError(
            "Independent reward validation failed. Policy training is locked."
        )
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
