"""Preregistered matrices, cost projection, and development-only admission."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import itertools
import json
import multiprocessing as mp
from pathlib import Path
from random import Random
from statistics import mean
from time import monotonic, time

from psr.utils import ROOT, commit, sha256

from .common import (
    A1,
    A2,
    A3,
    A_METHODS,
    C,
    CONFIG,
    E_METHODS,
    E,
    FPO,
    GLOBAL,
    PAPER,
    TERMINAL,
    OUT,
    Trial,
    atomic_json,
    cpu,
    digest,
    machine,
    read,
    source,
    write,
)
from .runner import run

TASKS = ("T1", "T2")
BUDGET = C["development_interactions"]
CONFIRM = C["confirmation_interactions"]
DEV = C["development_seeds"]
SEEDS = C["confirmation_seeds"]
METHODS_A_CONFIRM = {
    task: (A1, A2, A3, TERMINAL, GLOBAL, PAPER[task]) for task in TASKS
}
FAMILIES = {
    "confirm_e": dict(
        candidate=E,
        controls=[TERMINAL, GLOBAL, FPO],
        endpoints=C["primary"]["E_confirm"],
    ),
    "time_e": dict(
        candidate=E, controls=[TERMINAL, GLOBAL, FPO], endpoints=C["primary"]["E_time"]
    ),
    "confirm_a": dict(
        candidate=A3,
        controls=[A2, A1, TERMINAL, GLOBAL, "task-specific paper"],
        endpoints=C["primary"]["A_confirm"],
    ),
}


def spec(
    stage,
    task,
    method,
    seed,
    budget=BUDGET,
    lr=0.001,
    radius=0.02,
    protocol="ppo_aligned",
    seconds=0.0,
):
    key = {
        "profile": "profile",
        "confirm_e": "confirm",
        "time_e": "confirm",
        "confirm_a": "confirm",
        "pendulum": "pendulum",
    }.get(stage, "develop")
    return Trial(
        stage,
        task,
        method,
        seed,
        C["eval_seed"][key],
        budget,
        lr=lr,
        radius=radius,
        backend="shared_rank8" if method in (A2, A3) else "global_1",
        schedule="linear" if method == FPO else "constant",
        seconds=seconds,
        critic_protocol=protocol if method in A_METHODS else "native",
    )


def profile_specs():
    seed = C["profile_seed"]
    budget = C["profile_interactions"]
    specs = [
        spec("profile", task, method, seed, budget)
        for task in TASKS
        for method in dict.fromkeys(
            (*METHODS_A_CONFIRM[task], E) if task == "T2" else METHODS_A_CONFIRM[task]
        )
    ]
    specs.append(
        spec(
            "profile",
            "Pendulum-v1",
            "sb3_gaussian_ppo",
            seed,
            C["pendulum"]["eval_interval"],
        )
    )
    return specs


def critic_specs():
    return [
        spec("critic", task, method, seed, protocol=protocol)
        for task, method, seed, protocol in itertools.product(
            TASKS, A_METHODS, DEV, ("original", "ppo_aligned")
        )
    ]


def radius_specs():
    experiments = [
        spec("radius", task, method, seed, radius=radius)
        for task, method, seed, radius in itertools.product(
            TASKS, A_METHODS, DEV, C["a_radii"]
        )
        if radius != 0.02
    ]
    experiments.extend(
        spec("radius", task, method, seed, lr=lr)
        for task in TASKS
        for method in (TERMINAL, GLOBAL, PAPER[task])
        for seed, lr in itertools.product(DEV, C["ppo_learning_rates"])
    )
    return experiments


def item(pair):
    trial, deadline = pair
    if monotonic() >= deadline:
        return dict(
            config=asdict(trial), status="NOT_RUN", error="CPU wall cap reached"
        )
    try:
        if trial.task == "Pendulum-v1":
            from .pendulum import run as run_pendulum

            out = run_pendulum(trial, deadline)
        else:
            out = run(trial, deadline)
    except Exception as error:
        import traceback

        out = dict(
            config=asdict(trial),
            status="FAILED",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        atomic_json(OUT / "errors" / f"{trial.key}.json", out)
    print(
        trial.key,
        out["status"],
        f"train={out.get('training_seconds',0):.3f}",
        f"auc={out.get('auc')}",
        out.get("error") or "",
        flush=True,
    )
    return out


def matrix(specs, deadline, workers=None):
    workers = workers or C["workers"]
    jobs = [(s, deadline) for s in specs]
    if workers == 1:
        return [item(job) for job in jobs]
    with ProcessPoolExecutor(
        workers, mp_context=mp.get_context("spawn"), initializer=cpu
    ) as pool:
        return list(pool.map(item, jobs))


def profile(deadline):
    if (OUT / "profile.json").exists():
        return read("profile.json")
    began = monotonic()
    runs = matrix(profile_specs(), deadline)
    timings = defaultdict(dict)
    for r in runs:
        if r["status"] != "COMPLETE":
            raise RuntimeError(
                "Profile failed. Check run records before starting development."
            )
        s = r["config"]
        timings[s["task"]][s["method"]] = {
            k: r[k]
            for k in (
                "training_seconds",
                "evaluation_seconds",
                "initialization_seconds",
                "end_to_end_seconds",
            )
        } | {"interactions": r["interactions"], "id": r["id"]}

    def estimate(specs):
        seconds = 0.0
        for s in specs:
            t, m = s.task, s.method
            r = timings[t][m]
            ratio = s.budget / r["interactions"]
            seconds += (
                ratio * r["training_seconds"]
                + r["evaluation_seconds"]
                + r["initialization_seconds"]
            )
        return seconds / C["workers"]

    e_confirm, e_timed = e_specs()
    widest = [
        spec("confirm_a", task, m, seed, CONFIRM)
        for task in TASKS
        for m in METHODS_A_CONFIRM[task]
        for seed in SEEDS
    ]
    paired_time_baseline = sum(
        C["time_seconds"]
        + 1.5 * timings["T2"][s.method]["evaluation_seconds"]
        + timings["T2"][s.method]["initialization_seconds"]
        + 1.0
        for s in e_timed
    )
    p = C["pendulum"]
    pendulum_worst = (
        sum(
            p["extended_budget"]
            / p["eval_interval"]
            * (
                timings["Pendulum-v1"]["sb3_gaussian_ppo"]["training_seconds"]
                + timings["Pendulum-v1"]["sb3_gaussian_ppo"]["evaluation_seconds"]
            )
            for _ in DEV
        )
        / C["workers"]
    )
    stages = dict(
        realized_profile_wall_seconds=monotonic() - began,
        A_mechanism_and_independent_diagnostics_reserve_seconds=120,
        A_develop_wall_seconds=estimate(critic_specs() + radius_specs()),
        E_interaction_wall_seconds=estimate(e_confirm),
        E_exclusive_time_wall_seconds=paired_time_baseline,
        optional_A_confirm_both_tasks_wall_seconds=estimate(widest),
        Pendulum_upper_budget_wall_seconds=pendulum_worst,
        scheduling_and_BC_reserve_seconds=180,
    )
    result = dict(
        source={t: source(t) for t in (*TASKS, "Pendulum-v1")},
        inputs=dict(timings),
        projection=stages,
        estimated_wall_seconds=sum(stages.values()),
        cpu_limit_seconds=C["cpu_wall_cap_seconds"],
        workers=C["workers"],
    )
    write("profile.json", result)
    print(
        "PROFILE",
        json.dumps(stages),
        f"total={result['estimated_wall_seconds']:.1f}",
        flush=True,
    )
    return result


def e_specs():
    interactions = [
        spec("confirm_e", "T2", m, seed, CONFIRM, lr=C["E_lr"])
        for seed in SEEDS
        for m in E_METHODS
    ]
    timed = []
    for seed in SEEDS:
        methods = list(E_METHODS)
        Random(seed + C["seed_offsets"]["timed_order"]).shuffle(methods)
        timed.extend(
            spec(
                "time_e",
                "T2",
                m,
                seed,
                CONFIRM,
                lr=C["E_lr"],
                seconds=C["time_seconds"],
            )
            for m in methods
        )
    return interactions, timed


def a_selection(rows):
    by = defaultdict(dict)
    for row in rows:
        if row["status"] != "COMPLETE":
            continue
        s = row["config"]
        if s["critic_protocol"] == "original":
            continue
        key = s["radius"] if s["method"] in A_METHODS else s["lr"]
        by[s["task"], s["method"], key][s["seed"]] = row["auc"]
    selected = {}
    evidence = {}
    for task in TASKS:

        def pick(method, levels):
            valid = {
                i: by[task, method, i]
                for i in levels
                if set(by[task, method, i]) == set(DEV)
            }
            return max(valid, key=lambda i: mean(valid[i].values())) if valid else None

        chosen = {
            m: pick(m, C["ppo_learning_rates"]) for m in (TERMINAL, GLOBAL, PAPER[task])
        }
        chosen[A1] = pick(A1, C["a_radii"])
        selected[task] = chosen
        evidence[task] = {}
        for radius in C["a_radii"]:
            values = by[task, A3, radius]
            gains = {}
            for m in (TERMINAL, GLOBAL, PAPER[task]):
                opposing = by[task, m, chosen[m]]
                seeds = sorted(values.keys() & opposing.keys())
                delta = [values[i] - opposing[i] for i in seeds]
                gains[m] = dict(
                    mean=mean(delta) if delta else None,
                    wins=sum(x > 0 for x in delta),
                    n=len(delta),
                    per_seed=delta,
                )
            eligible = all(
                gains[m]["n"] == len(DEV)
                and gains[m]["mean"] >= C["practical_auc_gain"][task]
                and gains[m]["wins"] >= C["a_min_development_wins"]
                for m in (TERMINAL, GLOBAL)
            )
            controls_complete = set(by[task, A2, radius]) == set(DEV) and all(
                v is not None for v in chosen.values()
            )
            evidence[task][str(radius)] = dict(
                gains=gains, eligible=eligible and controls_complete
            )
    levels = [
        (radius, [t for t in TASKS if evidence[t][str(radius)]["eligible"]])
        for radius in C["a_radii"]
    ]

    def rank(one):
        radius, tasks = one
        lowest = min(
            (
                evidence[t][str(radius)]["gains"][m]["mean"]
                / C["practical_auc_gain"][t]
                for t in tasks
                for m in (TERMINAL, GLOBAL)
            ),
            default=0,
        )
        return len(tasks), lowest

    radius, tasks = max(levels, key=rank)
    confirm = []
    for task in tasks:
        for seed, method in itertools.product(SEEDS, METHODS_A_CONFIRM[task]):
            choice = selected[task][method] if method not in (A2, A3) else radius
            kwargs = {"radius": choice} if method in A_METHODS else {"lr": choice}
            confirm.append(spec("confirm_a", task, method, seed, CONFIRM, **kwargs))
    return dict(
        tasks=tasks, radius=radius if tasks else None, tuned=selected, gains=evidence
    ), confirm


def pendulum(deadline, projection):
    p = C["pendulum"]
    if monotonic() + projection["Pendulum_upper_budget_wall_seconds"] * 1.3 >= deadline:
        result = dict(
            status="NOT_RUN", error="Reserved remaining wall budget for E confirmation"
        )
        write("pendulum_gate.json", result)
        return result
    results = []
    for budget in (p["first_budget"], p["extended_budget"]):
        runs = matrix(
            [
                spec(
                    "pendulum",
                    "Pendulum-v1",
                    "sb3_gaussian_ppo",
                    seed,
                    budget,
                    radius=0.02 if budget == p["first_budget"] else 0.08,
                )
                for seed in DEV
            ],
            deadline,
        )
        result = dict(status="INCOMPLETE", budget=budget, stages=results)
        if not all(r["status"] == "COMPLETE" for r in runs):
            results.append(
                dict(budget=budget, gains=None, statuses=[r["status"] for r in runs])
            )
            break
        gains = [r["final_return"] - r["initial_return"] for r in runs]
        result.update(
            status="PASS_MINIMUM"
            if mean(gains) >= p["minimum_gain"]
            else "BELOW_MINIMUM"
        )
        results.append(dict(budget=budget, gains=gains, mean_gain=mean(gains)))
        if result["status"] == "PASS_MINIMUM":
            break
    write("pendulum_gate.json", result)
    return result


def verify_lock():
    lock = read("protocol_lock.json")
    if (
        digest({k: v for k, v in lock.items() if k != "lock_sha256"})
        != lock["lock_sha256"]
    ):
        raise ValueError("Protocol digest differs")
    if lock["workflow_sha256"] != sha256(Path(__file__)) or lock[
        "config_sha256"
    ] != sha256(CONFIG):
        raise ValueError("Frozen workflow or configuration differs")
    if any(source(t) != fingerprint for t, fingerprint in lock["source"].items()):
        raise ValueError("Frozen training sources differ")
    if lock["machine"] != machine():
        raise ValueError("Formal computation must finish on the frozen machine")
    return lock


def develop(deadline):
    if (OUT / "protocol_lock.json").exists():
        return verify_lock()
    from . import generalization, mechanism

    prof = profile(deadline)
    mechanism.execute()
    generalization.execute(deadline)
    rows = matrix(critic_specs(), deadline)
    rows.extend(matrix(radius_specs(), deadline))
    decision, a = a_selection(rows)
    projection = prof["projection"]
    e_win = (
        projection["E_interaction_wall_seconds"]
        + projection["E_exclusive_time_wall_seconds"]
    )
    pend = pendulum(deadline - e_win * 1.2, projection)
    e, t = e_specs()
    lock = dict(
        actual_base=commit(),
        reviewed_base=C["reviewed_base"],
        settings=C,
        machine=machine(),
        config_sha256=sha256(CONFIG),
        workflow_sha256=sha256(Path(__file__)),
        source={t: source(t) for t in (*TASKS, *mechanism.TASKS, "Pendulum-v1")},
        frozen_unix=time(),
        families=FAMILIES,
        profile_sha256=sha256(OUT / "profile.json"),
        development=dict(A=decision, Pendulum=pend),
        dev_expected=[asdict(r) for r in critic_specs() + radius_specs()],
        confirmation={
            "confirm_e": [asdict(r) for r in e],
            "time_e": [asdict(r) for r in t],
            "confirm_a": [asdict(r) for r in a],
        },
        exact_kl_scope="analytic Y only; neural diagnostic sample fixes U",
        E_origin_v3_lock=sha256(ROOT / "results/cpu_gate_v3/protocol_lock.json"),
        time_primary="Left-held causal Return-AUC from completed evaluations. Final actor is last completed update at or before 60 online seconds. Discard crossing update.",
        E_critics="v3 native optimizer and critic. terminal, global_1 and shared_rank8 match.",
    )
    lock["lock_sha256"] = digest(lock)
    write("protocol_lock.json", lock)
    print(
        "FROZEN",
        lock["lock_sha256"],
        f"A admitted tasks={decision['tasks']}",
        flush=True,
    )
    return lock


def confirm(deadline):
    lock = verify_lock()
    profile_projection = read("profile.json")["projection"]
    stages = {}
    for name, estimate_key in (
        ("confirm_e", "E_interaction_wall_seconds"),
        ("time_e", "E_exclusive_time_wall_seconds"),
        ("confirm_a", "optional_A_confirm_both_tasks_wall_seconds"),
    ):
        specs = [Trial(**s) for s in lock["confirmation"][name]]
        if not specs:
            stages[name] = dict(
                status="NOT_RUN",
                reason="A3 did not pass the cheap-control development gate",
                eligible=0,
                complete=0,
            )
            continue
        estimate = profile_projection[estimate_key]
        if name == "confirm_a":
            estimate *= len(lock["development"]["A"]["tasks"]) / len(TASKS)
        if monotonic() + estimate * 1.15 >= deadline:
            stages[name] = dict(
                status="NOT_RUN",
                reason="Not enough reserved wall budget for the full paired matrix",
                eligible=len(specs),
                complete=0,
            )
            continue
        rows = matrix(specs, deadline, workers=1 if name == "time_e" else None)
        statuses = [r["status"] for r in rows]
        stages[name] = dict(
            status="COMPLETE"
            if all(x == "COMPLETE" for x in statuses)
            else "INCOMPLETE",
            eligible=len(specs),
            complete=statuses.count("COMPLETE"),
            failed=statuses.count("FAILED"),
        )
        write("confirmation_status.json", stages)
    write("confirmation_status.json", stages)
    return stages
