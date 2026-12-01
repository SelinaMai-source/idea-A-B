"""Profile, then freeze and run independently paired route matrices."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import multiprocessing as mp
from random import Random
from statistics import mean
from time import monotonic, time

from psr.utils import commit

from .common import (
    C,
    OUT,
    ROUTES,
    Run,
    allowed_lock_source,
    cpu,
    digest,
    load,
    machine,
    source,
    write,
)
from .runner import worker

R1, R2, R3 = ROUTES
M1 = (
    "terminal_only_exact",
    "global_1",
    "identity",
    "partial",
    "full",
    "fpo_adapted",
    "shared_rank8",
    "posterior_bound_M4",
)
M2 = (
    "random_prefix",
    "one_step",
    "retrace",
    "coin_dr",
    "uniform_commit_dr",
    "optimized_q",
    "optimized_dr",
)
M3 = (
    "uniform",
    "bc_loss",
    "local_progress",
    "one_step_terminal",
    "structural_coverage",
    "lowest_success",
    "probe_balanced",
    "bundle",
)
SCENES = {route: C[f"R{i}"]["train_scenes"] for i, route in enumerate(ROUTES, 1)}
PROTOCOL = OUT / "protocol_lock.json"
HELDOUT = OUT / "confirmation_lock.json"
SETUP = OUT / "common_calibration.json"


def make(route, phase, scene, method, seed, k=0):
    budget = C["budget"][route]
    return Run(
        route,
        phase,
        scene,
        method,
        seed,
        budget["confirm" if phase == "timed" else phase],
        seconds=budget["seconds"] if phase == "timed" else 0.0,
        fixed_k=k,
    )


def development_specs():
    out = []
    for route, methods in zip(ROUTES, (M1, M2, M3)):
        for scene in SCENES[route]:
            members = [
                m
                for m in methods
                if route != R1 or scene in ("T1", "T2") or m not in M1[-2:]
            ]
            for seed in C["development_seeds"]:
                out.extend(make(route, "develop", scene, m, seed) for m in members)
                if route == R2:
                    fixed = [1, 2, 4, 8, 16] if scene.endswith("16") else [1, 2, 4, 8]
                    out.extend(
                        make(route, "develop", scene, f"fixed_{k}", seed, k)
                        for k in fixed
                    )
    return out


def profile_specs():
    seed = C["profile_seed"]
    return [
        *[
            make(R1, "profile", scene, m, seed)
            for scene in ("T1", "T2", "heldout_coupling")
            for m in ("terminal_only_exact", "full", "fpo_adapted")
        ],
        *[
            make(R2, "profile", "unseen_contact16", m, seed)
            for m in ("one_step", "optimized_dr")
        ],
        *[
            make(R3, "profile", "unseen_shift", m, seed)
            for m in ("uniform", "bundle", "one_step_terminal")
        ],
    ]


def matrix(specs, setup, deadline, workers=None):
    workers = workers or C["workers"]
    jobs = [(s, setup, deadline) for s in specs]
    if workers == 1:
        return [worker(j) for j in jobs]
    with ProcessPoolExecutor(
        workers, mp_context=mp.get_context("spawn"), initializer=cpu
    ) as pool:
        return list(pool.map(worker, jobs))


def freeze(path, payload):
    payload["sha256"] = digest(payload)
    write(path, payload)
    return payload


def verify_lock(path):
    lock = load(path)
    if digest({k: v for k, v in lock.items() if k != "sha256"}) != lock[
        "sha256"
    ] or not allowed_lock_source(lock["source"]):
        raise ValueError(f"Locked source/config differs in {path.name}")
    return lock


def verify_math():
    from .checks import execute

    result = execute()
    write(OUT / "mathematical_checks.json", result)
    return result


def profile(deadline):
    if PROTOCOL.exists():
        verify_lock(PROTOCOL)
    else:
        from .interruption_probe import generation_cost

        setup = {"generation_cost": {str(h): generation_cost(h) for h in (8, 16)}}
        write(SETUP, setup)
        freeze(
            PROTOCOL,
            dict(
                source=source(),
                base=commit(),
                reviewed_v3_1=C["reviewed_v3_1"],
                machine=machine(),
                frozen_unix=time(),
                settings=C,
                calibration=digest(setup),
                profile=[asdict(s) for s in profile_specs()],
                development=[asdict(s) for s in development_specs()],
                selection={
                    R1: "Choose one of partial/full by the mean weak_coupling selection AUC. Terminal, global, identity and FPO remain.",
                    R2: "Both optimized objectives stay. Fixed K by compatible-H development mean. Keep all simple learning controls.",
                    R3: "Choose strongest cheap control across development scenes. Keep weakest first, same-probe balanced and local progress in confirmation.",
                },
                timed="Each held-out seed shuffles arms. Full update snapshot common; no post-cutoff policy in the primary step-held AUC.",
            ),
        )
    setup = load(SETUP)
    assert verify_lock(PROTOCOL)["calibration"] == digest(setup)
    if (OUT / "profile.json").exists():
        return load(OUT / "profile.json")
    start = monotonic()
    rows = matrix(profile_specs(), setup, deadline)
    if any(r["status"] != "COMPLETE" for r in rows):
        raise RuntimeError(
            "One or more profile runs failed. See results before continuing."
        )
    worst = {}
    for route in ROUTES:
        candidates = [r for r in rows if r["config"]["route"] == route]
        worst[route] = max(
            r["training_seconds"] / max(1, r["cost"]) for r in candidates
        )
    dev = sum(worst[s.route] * s.budget for s in development_specs()) / C["workers"]
    confirmation_num = {R1: 5, R2: 8, R3: 10}
    n = len(C["confirmation_seeds"])
    equal = (
        sum(
            worst[r] * C["budget"][r]["confirm"] * k * n
            for r, k in confirmation_num.items()
        )
        / C["workers"]
    )
    timed = sum(
        (C["budget"][r]["seconds"] + 4) * k * n for r, k in confirmation_num.items()
    )
    result = dict(
        route_worst_profile_seconds_per_unit=worst,
        profile_wall_seconds=monotonic() - start,
        projected_stages_seconds=dict(
            develop=dev, confirm=equal, timed_with_eval=timed
        ),
        projected_wall_seconds=dev + equal + timed + 300,
        cap_seconds=C["wall_limit_seconds"],
        profile_ids=[r["id"] for r in rows],
    )
    write(OUT / "profile.json", result)
    print("PROFILE", result["projected_wall_seconds"], flush=True)
    return result


def lock_confirmation(records):
    signals = defaultdict(list)
    for r in records:
        if r["status"] == "COMPLETE":
            s = r["config"]
            method = s["method"]
            signals[s["route"], s["scene"], method].append(r["auc"])

    def avg(route, scene, method):
        values = signals[route, scene, method]
        if len(values) != len(C["development_seeds"]):
            raise ValueError(f"Development incomplete for {route}/{scene}/{method}")
        return mean(values)

    a = max(("partial", "full"), key=lambda m: avg(R1, "weak_coupling", m))
    fixed = max((1, 2, 4, 8, 16), key=lambda k: avg(R2, "contact16", f"fixed_{k}"))
    simple = max(
        ("uniform", "bc_loss", "structural_coverage"),
        key=lambda m: mean(avg(R3, scene, m) for scene in SCENES[R3]),
    )
    options = {
        R1: {
            C["R1"]["confirm_scene"]: (
                a,
                "terminal_only_exact",
                "global_1",
                "identity",
                "fpo_adapted",
            )
        },
        R2: {
            C["R2"]["confirm_scene"]: (
                "optimized_dr",
                "optimized_q",
                "one_step",
                "retrace",
                "coin_dr",
                "uniform_commit_dr",
                "random_prefix",
                "best_fixed",
            )
        },
        R3: {
            scene: (
                "bundle",
                simple,
                "probe_balanced",
                "lowest_success",
                "local_progress",
            )
            for scene in C["R3"]["confirm_scenes"]
        },
    }
    specs = {"confirm": [], "timed": []}
    for route in ROUTES:
        for scene, methods in options[route].items():
            for seed in C["confirmation_seeds"]:
                for phase in specs:
                    order = list(methods)
                    if phase == "timed":
                        Random(seed + C["route_offsets"][route] + 1231).shuffle(order)
                    specs[phase].extend(
                        make(
                            route,
                            phase,
                            scene,
                            m,
                            seed,
                            fixed if m == "best_fixed" else 0,
                        )
                        for m in order
                    )
    candidates = {R1: [a], R2: ["optimized_dr", "optimized_q"], R3: ["bundle"]}
    families = {
        R1: {a: ["terminal_only_exact", "global_1", "identity", "fpo_adapted"]},
        R2: {
            "optimized_dr": [
                "one_step",
                "retrace",
                "uniform_commit_dr",
                "optimized_q",
                "best_fixed",
                "coin_dr",
            ],
            "optimized_q": ["one_step", "best_fixed"],
        },
        R3: {"bundle": [simple, "probe_balanced", "lowest_success", "local_progress"]},
    }
    return freeze(
        HELDOUT,
        dict(
            source=source(),
            preregistration=verify_lock(PROTOCOL)["sha256"],
            frozen_unix=time(),
            selected={"alpha_method": a, "fixed_K": fixed, "simple_replay": simple},
            candidates=candidates,
            families=families,
            endpoint_families=C["statistics"],
            matrix={p: [asdict(s) for s in v] for p, v in specs.items()},
        ),
    )


def develop(deadline):
    estimate = profile(deadline)
    if HELDOUT.exists():
        return verify_lock(HELDOUT)
    verify_math()
    setup = load(SETUP)
    result = []
    rows = development_specs()
    for route in ROUTES:
        if monotonic() >= deadline:
            break
        result.extend(matrix([s for s in rows if s.route == route], setup, deadline))
    incomplete = [r for r in result if r["status"] != "COMPLETE"]
    if incomplete or len(result) != len(rows):
        write(
            OUT / "budget_not_run.json",
            dict(
                reason="incomplete development",
                completed=sum(r["status"] == "COMPLETE" for r in result),
                expected=len(rows),
                projected=estimate,
            ),
        )
        raise RuntimeError(
            "Development incomplete; no held-out tuning or partial confirmation was performed"
        )
    from .transport_ratio import toy_learning

    oracles = []
    for seed in C["development_seeds"]:
        for name in ("identity", "partial", "full", "exact_U", "exact_Y"):
            if monotonic() < deadline:
                oracles.append(toy_learning(seed + 3100000, name))
    write(OUT / "analytic_oracle_learning.json", oracles)
    lock = lock_confirmation(result)
    print("FROZEN", lock["sha256"], lock["selected"], flush=True)
    return lock


def confirm(deadline):
    lock = verify_lock(HELDOUT)
    preregistered = verify_lock(PROTOCOL)
    assert lock["preregistration"] == preregistered["sha256"]
    if machine() != preregistered["machine"]:
        raise ValueError("Confirmation must run on the registered CPU environment")
    setup = load(SETUP)
    assert digest(setup) == preregistered["calibration"]
    projected = load(OUT / "profile.json")
    status = {}
    for route in ROUTES:
        for phase in ("confirm", "timed"):
            rows = [Run(**d) for d in lock["matrix"][phase] if d["route"] == route]
            estimate = (
                sum(s.seconds + 3 for s in rows)
                if phase == "timed"
                else sum(
                    s.budget * projected["route_worst_profile_seconds_per_unit"][route]
                    for s in rows
                )
                / C["workers"]
            )
            if monotonic() + estimate * 1.1 >= deadline:
                status[f"{route}/{phase}"] = dict(
                    expected=len(rows),
                    complete=0,
                    status="NOT_RUN",
                    reason="Full matrix exceeds remaining wall budget",
                )
            else:
                results = matrix(
                    rows, setup, deadline, workers=1 if phase == "timed" else None
                )
                complete = sum(x["status"] == "COMPLETE" for x in results)
                status[f"{route}/{phase}"] = dict(
                    expected=len(rows),
                    complete=complete,
                    status="COMPLETE" if complete == len(rows) else "INCOMPLETE",
                    failed=sum(x["status"] == "FAILED" for x in results),
                )
            write(OUT / "execution.json", status)
    return status
