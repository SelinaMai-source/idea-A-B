"""Development gates, locked confirmations and randomized exclusive timing."""

from collections import defaultdict
from dataclasses import replace
import math
from random import Random
from statistics import mean
import time

from psr.cpu_gate.common import TERMINAL
from psr.cpu_gate_v2.runner import machine
from psr.utils import sha256

from .common import C, OUT, CONFIG, digest, read, validate_lock, write
from .matrix import matrix, p1_specs
from .neural import TASKS, PAPERS, bc_checkpoint, eval_pool
from .runner import Run, source

A1, A2, A3 = "joint_KL_M1", "joint_KL_M4", "posterior_bound_M4"
P1_TASKS = ("LinearContext", "LinearSequence")
V2_SHA = "12483cd8064b567d6b8124ba42d2519ca479ce2c"
BACKENDS = ("global_1", "shared_rank8")


def best(rows, seeds):
    blocks = defaultdict(dict)
    for r in rows:
        z = r["config"]
        if r["status"] == "COMPLETE":
            key = (
                z["task"],
                z["method"],
                z["lr"],
                z["radius"],
                z["backend"],
                z["head_steps"],
            )
            blocks[key][z["seed"]] = r
    best_rows = defaultdict(dict)
    for (task, method, *_), group in blocks.items():
        if set(group) != set(seeds):
            continue
        previous = best_rows[task].get(method)
        if previous is None or mean(r["auc"] for r in group.values()) > mean(
            r["auc"] for r in previous.values()
        ):
            best_rows[task][method] = group
    return best_rows


def paired(candidate, reference):
    diffs = [
        candidate[s]["auc"] - reference[s]["auc"]
        for s in sorted(candidate.keys() & reference.keys())
    ]
    return dict(
        gain=mean(diffs), wins=sum(d > 0 for d in diffs), n=len(diffs), per_seed=diffs
    )


def chosen(group):
    z = next(iter(group.values()))["config"]
    return {k: z[k] for k in ("lr", "radius", "backend", "head_steps", "schedule")}


def p1_decision(rows):
    picks = best(rows, C["p1_seeds"])
    evidence = {}
    for task in P1_TASKS:
        results = picks[task]
        if len(results) < 9:
            raise ValueError(f"P1 missing matched methods in {task}")
        means = {m: mean(r["auc"] for r in g.values()) for m, g in results.items()}

        def floor(reference):
            return abs(means[reference]) * C["p1_practical_gain_fraction"]

        closest = max((A1, A2), key=means.get)
        cheap = max(("terminal", "unclipped", "global_1"), key=means.get)
        trust = paired(results[A3], results[closest])
        y = paired(results["exact_Y"], results["terminal"])
        u = paired(results["exact_U"], results["terminal"])
        gate = paired(results["oracle_gate"], results[cheap])
        evidence[task] = dict(
            auc=means,
            chosen={m: chosen(g) for m, g in results.items()},
            bound_vs_constraint=trust,
            bound_control=closest,
            exact_Y_vs_terminal=y,
            exact_U_vs_terminal=u,
            oracle_vs_best_cheap=gate,
            gate_control=cheap,
            target_insufficient=y["gain"] >= floor("terminal")
            and u["gain"] < floor("terminal"),
            exact_Y_practical=y["gain"] >= floor("terminal") and y["wins"] >= 2,
            advance_A=trust["gain"] >= floor(closest) and trust["wins"] >= 2,
            advance_B=gate["gain"] >= floor(cheap) and gate["wins"] >= 2,
        )
    advance_a = any(
        r["advance_A"] and r["exact_Y_practical"] for r in evidence.values()
    )
    advance_b = any(
        r["advance_B"] and r["exact_Y_practical"] for r in evidence.values()
    )
    radius = chosen(picks["LinearSequence"][A3])["radius"]
    m1_radius = chosen(picks["LinearSequence"][A1])["radius"]
    return dict(
        tasks=evidence,
        advance_A=advance_a,
        advance_B=advance_b,
        radius=radius,
        m1_radius=m1_radius,
    )


def pretrain(seeds, dp=True):
    for seed in seeds:
        for family in ("flow", "diffusion") if dp else ("flow",):
            bc_checkpoint(seed, family)


def backend_probe(radius, deadline):
    seed = 33201
    candidates = matrix(
        [
            Run("backend", "T1", A3, seed, 65301, 1024, radius=radius, backend=name)
            for name in BACKENDS
        ],
        deadline,
        workers=1,
    )
    scores = {}
    for r in candidates:
        if r["status"] == "COMPLETE":
            scores[r["config"]["backend"]] = (
                r["diagnostics"]["empirical_tightening"][0] / r["training_seconds"]
            )
    if not scores:
        raise ValueError("No valid posterior backend probe")
    result = dict(
        chosen=max(scores, key=scores.get),
        tightening_per_training_second=scores,
        runs=[r["id"] for r in candidates],
        M=4,
        condition="entire prefix path U",
    )
    write("posterior_backend.json", result)
    return result["chosen"]


def p2_development_specs(gate, backend):
    rows = []
    for task in TASKS:
        methods = [TERMINAL, "global_1", "shared_rank8", *PAPERS]
        if gate["advance_A"]:
            methods.extend([A1, A2, A3])
        if gate["advance_B"]:
            methods.extend(["cross_fitted_gate", "unclipped_terminal"])
        for method in methods:
            trust = method in (A1, A2, A3)
            settings = (
                [
                    dict(
                        radius=gate["m1_radius"] if method == A1 else gate["radius"],
                        backend=backend,
                    )
                ]
                if trust
                else [
                    dict(
                        lr=value,
                        schedule="linear" if method == "fpo_adapted" else "constant",
                        head_steps=steps,
                    )
                    for value in C["baseline_lrs"]
                    for steps in (
                        C["head_steps"] if method == "cross_fitted_gate" else [0]
                    )
                ]
            )
            for setting in settings:
                for seed in C["development_seeds"]:
                    rows.append(
                        Run(
                            "develop",
                            task,
                            method,
                            seed,
                            C["development_eval_seed"],
                            C["develop_budget"],
                            **setting,
                        )
                    )
    return rows


def freeze(p1, rows, deadline, superseded=None):
    picks = best(rows, C["development_seeds"])
    candidate_tasks = {}
    for task in TASKS:
        g = picks[task]
        qualified = {}
        for method, controls in [
            (A3, (A1, A2)),
            ("cross_fitted_gate", (TERMINAL, "unclipped_terminal", "global_1")),
        ]:
            if method not in g:
                continue
            comparator = max(
                controls, key=lambda m: mean(r["auc"] for r in g[m].values())
            )
            comparison = paired(g[method], g[comparator])
            qualified[method] = dict(
                control=comparator,
                required_gain=C["p2_practical_return_gain"][task],
                **comparison,
                eligible=comparison["wins"] >= 2
                and comparison["gain"] >= C["p2_practical_return_gain"][task],
            )
        candidate_tasks[task] = qualified
    admitted = {
        method
        for group in candidate_tasks.values()
        for method, row in group.items()
        if row["eligible"]
    }
    configurations = {}
    for task in TASKS:
        group = picks[task]
        nonstrict = max(PAPERS, key=lambda m: mean(r["auc"] for r in group[m].values()))
        selected = [TERMINAL, "global_1", "shared_rank8", "fpo_adapted", nonstrict]
        if task == "T1":
            selected = list(dict.fromkeys(selected + list(PAPERS)))
        if A3 in admitted:
            selected.extend([A1, A2, A3])
        if "cross_fitted_gate" in admitted:
            selected.extend(["cross_fitted_gate", "unclipped_terminal"])
        configurations[task] = {m: chosen(group[m]) for m in dict.fromkeys(selected)}
    methods = [TERMINAL, "global_1", "fpo_adapted", *sorted(admitted)]
    probe = matrix(
        [
            Run("throughput", "T1", m, 33201, 65301, 2048, **configurations["T1"][m])
            for m in methods
        ],
        deadline,
        workers=1,
    )
    if any(r["status"] != "COMPLETE" for r in probe):
        raise RuntimeError("Fixed-time throughput probe incomplete")
    seconds = max(
        C["time_minimum_seconds"],
        5 * math.ceil(max(r["training_seconds"] for r in probe) * 4 / 5),
    )
    if superseded is not None:
        seconds = superseded["timed"]["seconds"]
    estimate = sum(
        mean(
            r["training_seconds"] + r["evaluation_seconds"]
            for r in picks[t][m].values()
        )
        for t, methods_map in configurations.items()
        for m in methods_map
    )
    estimate *= (
        len(C["confirmation_seeds"])
        * C["confirm_budget"]
        / C["develop_budget"]
        / C["workers"]
    )
    pendulum = picks["Pendulum-v1"]
    improvement = max(
        mean(r["final_return"] - r["initial_return"] for r in group.values())
        for group in pendulum.values()
    )
    lock = dict(
        settings=C,
        prior_commit=V2_SHA,
        config_sha256=sha256(CONFIG),
        source_sha256={t: source(t) for t in (*P1_TASKS, *TASKS)},
        selection_sha256=sha256(__file__),
        machine=machine(),
        frozen_unix=time.time(),
        P1=p1,
        development_admission=candidate_tasks,
        admitted_routes=sorted(admitted),
        confirmation_methods=configurations,
        confirmation_eval_seed=C["confirmation_eval_seed"],
        evaluation_pools={t: eval_pool(t, C["confirmation_eval_seed"]) for t in TASKS},
        BC={
            "scheme": "train_seed+400000 for data; offsets +1 initialization +2 batch order +3 perturbation +4 validation",
            "T1_split": [4096, 1024],
            "updates": C["bc_steps"],
        },
        confirm_budget=C["confirm_budget"],
        confirm_seeds=C["confirmation_seeds"],
        timed=dict(
            task="T1",
            methods=methods,
            seconds=seconds,
            seeds=C["confirmation_seeds"],
            schedule="seed-shuffled; warm-up 256 interactions then restore; FPO elapsed-time decay",
            throughput_probe_ids=[r["id"] for r in probe],
            throughput_seconds={
                r["config"]["method"]: r["training_seconds"] for r in probe
            },
        ),
        pendulum_develop_best_improvement=improvement,
        pendulum_budget_rule="The prespecified 4x confirmation budget is a common extension of development.",
        estimated_confirmation_wall_seconds=estimate,
        estimated_timing_wall_seconds=len(methods)
        * len(C["confirmation_seeds"])
        * seconds,
        primary="Within-task return AUC; larger is better; paired seed-level t intervals; Holm within task+budget",
    )
    if superseded is not None:
        validate_lock(superseded)
        for key in (
            "confirmation_methods",
            "confirmation_eval_seed",
            "confirm_budget",
            "confirm_seeds",
            "admitted_routes",
            "evaluation_pools",
        ):
            if lock[key] != superseded[key]:
                raise ValueError(
                    f"Diagnostic repair changed the locked experiment: {key}"
                )
        for key in ("task", "methods", "seconds", "seeds"):
            if lock["timed"][key] != superseded["timed"][key]:
                raise ValueError(
                    f"Diagnostic repair changed the locked timing plan: {key}"
                )
        lock["supersedes"] = superseded["lock_sha256"]
        lock["supersession_reason"] = (
            "Clone old parameter storage for execution-KL and directional-Fisher diagnostics; no method, tuning, seeds or budgets changed."
        )
    lock["lock_sha256"] = digest(lock)
    write("protocol_lock.json", lock)
    return lock


def verify_lock():
    lock = read("protocol_lock.json")
    validate_lock(lock)
    if lock["config_sha256"] != sha256(CONFIG) or lock["selection_sha256"] != sha256(
        __file__
    ):
        raise ValueError("Experiment configuration/scheduling changed after lock")
    for task, expected in lock["source_sha256"].items():
        if source(task) != expected:
            raise ValueError(f"Training sources changed after lock for {task}")
    if machine() != lock["machine"]:
        raise ValueError(
            "Official matrix must resume on the original machine and dependency configuration"
        )
    return lock


def develop(deadline):
    if (OUT / "protocol_lock.json").exists():
        return verify_lock()
    archived = "protocol_lock_before_diagnostic_fix.json"
    superseded = read(archived) if (OUT / archived).exists() else None
    specs = p1_specs()
    p1_rows = matrix(specs, deadline)
    gate = p1_decision(p1_rows)
    write("p1_decision.json", gate)
    if gate["advance_B"]:
        candidates = [
            replace(s, stage="p1_gate", method="cross_fitted_gate", head_steps=steps)
            for s in specs
            if s.method == "oracle_gate" and s.lr == 0.012
            for steps in C["head_steps"]
        ]
        matrix(candidates, deadline)
    pretrain(C["development_seeds"])
    if superseded is not None:
        backend = superseded["confirmation_methods"]["T1"][A3]["backend"]
        measured = backend_probe(gate["radius"], deadline)
        evidence = read("posterior_backend.json")
        evidence.update(
            chosen=backend,
            probe_best=measured,
            selection="Keep the backend from the superseded lock; diagnostic correction only.",
        )
        write("posterior_backend.json", evidence)
    else:
        backend = (
            backend_probe(gate["radius"], deadline) if gate["advance_A"] else "global_1"
        )
    rows = matrix(p2_development_specs(gate, backend), deadline)
    return freeze(gate, rows, deadline, superseded)


def confirmation_specs(lock):
    return [
        Run(
            "confirm",
            task,
            method,
            seed,
            lock["confirmation_eval_seed"],
            lock["confirm_budget"],
            **cfg,
        )
        for task, methods in lock["confirmation_methods"].items()
        for seed in lock["confirm_seeds"]
        for method, cfg in methods.items()
    ]


def timed_specs(lock):
    timed = lock["timed"]
    rows = []
    for seed in timed["seeds"]:
        order = timed["methods"].copy()
        Random(seed + 574321).shuffle(order)
        for method in order:
            rows.append(
                Run(
                    "time",
                    timed["task"],
                    method,
                    seed,
                    lock["confirmation_eval_seed"],
                    lock["confirm_budget"],
                    seconds=timed["seconds"],
                    **lock["confirmation_methods"][timed["task"]][method],
                )
            )
    return rows


def confirm(deadline):
    lock = verify_lock()
    pretrain(lock["confirm_seeds"])
    matrix(confirmation_specs(lock), deadline)
    matrix(timed_specs(lock), deadline, workers=1)
    write("execution_status.json", dict(status="COMPLETE", lock=lock["lock_sha256"]))
