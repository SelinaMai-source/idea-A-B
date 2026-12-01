"""Held-out, independently charged old-policy score and constraint diagnostics."""

import copy
import math
from pathlib import Path
from statistics import mean, stdev
from time import monotonic, perf_counter

import torch

from psr.cpu_gate.tasks import Grid
from psr.cpu_gate_v3.neural import Density, collect
from psr.cpu_gate_v3.objectives import constraint, flat, logmean, trust_step
from psr.utils import model_hash, sha256

from .common import A2, A3, C, TERMINAL, Trial, csv, rng, source, write
from .neural import Problem

CFG = C["independent_diagnostics"]


def bank(problem, frozen, seed, decisions):
    """Start independent task episodes and retain only genuinely collected data."""
    gen = {key: rng(seed + i) for i, key in enumerate(problem.random, 1)}
    if problem.config.task == "T2":
        problem.envs = [Grid(seed * 31 + i) for i in range(16)]
    problem.random = gen
    problem.episodes = list(range(16))
    problem.next_episode = 16
    start = perf_counter()
    batch, _ = collect(
        problem, frozen, decisions * (2 if problem.config.task == "T2" else 1)
    )
    obs, _, trace, advantage, _, charged, primitive = batch
    sampled_seconds = perf_counter() - start
    start = perf_counter()
    states, _ = problem.candidates(frozen, obs, trace, gen)
    return dict(
        obs=obs,
        states=states,
        advantage=advantage,
        seed=seed,
        interactions=charged,
        primitive_interactions=primitive,
        sampling_seconds=sampled_seconds,
        posterior_seconds=perf_counter() - start,
    )


def describe(batch):
    return {k: v for k, v in batch.items() if isinstance(v, (int, float))}


def standard_error(values):
    return stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None


def run(task, seed):
    stamp = perf_counter()
    spec = Trial("diagnostics", task, TERMINAL, seed, C["eval_seed"]["develop"], 8192)
    problem = Problem(spec)
    warmed = 0
    while warmed < CFG["old_warm_interactions"]:
        amount, _ = problem.update(CFG["old_warm_interactions"] - warmed)
        warmed += amount
    warm_seconds = perf_counter() - stamp
    frozen = copy.deepcopy(problem.actor).eval().requires_grad_(False)
    problem.config = Trial(
        "diagnostics",
        task,
        A2,
        seed,
        C["eval_seed"]["develop"],
        8192,
        radius=0.02,
        backend="shared_rank8",
    )
    pool_seed = seed + C["seed_offsets"]["diagnostics"]
    train = bank(problem, frozen, pool_seed, CFG["train_decisions"])
    heldout = [
        bank(problem, frozen, pool_seed + 100 * (i + 1), CFG["block_decisions"])
        for i in range(CFG["blocks"])
    ]
    critic = problem.critic
    rows, metric = [], []
    for method in (A2, A3):
        policy = copy.deepcopy(frozen).requires_grad_(True)
        scorer = Density(policy)
        names, parameters = zip(*scorer.named_parameters())
        old = tuple(p.detach().clone() for p in parameters)
        use_bound = method == A3
        center = train["advantage"].mean()
        std = train["advantage"].std(unbiased=False) + 1e-8

        def density(theta, batch):
            return torch.func.functional_call(
                scorer, dict(zip(names, theta)), (batch["obs"], batch["states"])
            )

        a = (train["advantage"] - center) / std
        change = trust_step(
            parameters, lambda theta: density(theta, train), a, 0.02, use_bound
        )
        new = tuple(p.detach().clone() for p in parameters)
        direction = tuple(v - u for v, u in zip(new, old))
        norm = flat(direction).norm()
        projection_direction = tuple(x / norm if norm > 0 else x for x in direction)

        def estimates(batch):
            with torch.no_grad():
                lr = density(new, batch) - density(old, batch)
                r = logmean(lr).exp()
                advantage = (batch["advantage"] - center) / std
                return dict(
                    bound=float(constraint(lr, True)),
                    mean_log=float(constraint(lr, False)),
                    ratio_mean=float(r.mean()),
                    surrogate_gain=float((advantage * (r - 1)).mean()),
                )

        mark = perf_counter()
        training = estimates(train)
        test = [estimates(b) for b in heldout]
        heldout_seconds = perf_counter() - mark
        result = dict(
            task=task,
            seed=seed,
            method=method,
            conditioning="U",
            radius=0.02,
            actor_before_sha256=model_hash(frozen),
            critic_sha256=model_hash(critic),
            actor_after_sha256=model_hash(policy),
            warm_interactions=warmed,
            warm_seconds=warm_seconds,
            accepted=change["line_search_accepted"],
            heldout_blocks=len(test),
            train_bank=describe(train),
            heldout_banks=[describe(b) for b in heldout],
            eval_seconds=heldout_seconds,
            metric_seconds=change["metric_seconds"],
            line_search_seconds=change["line_search_seconds"],
            projection_seconds=change["projection_seconds"],
            heldout_per_block=test,
        )
        for key in training:
            obs = [b[key] for b in test]
            result[f"train_{key}"] = training[key]
            result[f"heldout_{key}"] = mean(obs)
            result[f"heldout_{key}_se"] = standard_error(obs)
            result[f"train_minus_heldout_{key}"] = training[key] - mean(obs)
        result["train_bound_below_heldout_estimate"] = (
            training["bound"] < result["heldout_bound"]
        )
        key = "bound" if use_bound else "mean_log"
        result["heldout_constraint_crosses_nominal_radius"] = (
            training[key] <= 0.02 < result[f"heldout_{key}"]
        )
        mark = perf_counter()
        vectors = []
        concat = {
            key: torch.cat([s[key] for s in heldout]) for key in ("obs", "states")
        }
        with torch.no_grad():
            _, project = torch.func.jvp(
                lambda *theta: density(theta, concat), old, projection_direction
            )
            for n in CFG["metric_sizes"]:
                x = project.reshape(-1, n, project.shape[1])
                fm = x.mean(2).square().mean(1).tolist()
                fx = x.square().mean((1, 2)).tolist()
                for index, (joint, averaged) in enumerate(zip(fx, fm)):
                    vectors.append(
                        dict(
                            task=task,
                            seed=seed,
                            method=method,
                            n=n,
                            group=index,
                            FX=joint,
                            FM=averaged,
                        )
                    )
        result["metric_probe_seconds"] = perf_counter() - mark
        rows.append(result)
        metric.extend(vectors)
    return rows, metric


def execute(deadline):
    diagnostics, metric = [], []
    for task in ("T1", "T2"):
        for seed in C["development_seeds"]:
            if monotonic() >= deadline:
                break
            pair, probes = run(task, seed)
            diagnostics.extend(pair)
            metric.extend(probes)
    write(
        "independent_diagnostics.json",
        dict(
            source={task: source(task) for task in ("T1", "T2")},
            diagnostics_sha256=sha256(Path(__file__)),
            config=CFG,
            rows=diagnostics,
            metric_rows=metric,
        ),
    )
    if diagnostics:
        csv(
            "independent_diagnostics.csv",
            [
                {k: v for k, v in row.items() if not isinstance(v, (list, dict))}
                | dict(
                    training_diagnostic_interactions=row["train_bank"]["interactions"],
                    heldout_diagnostic_interactions=sum(
                        x["interactions"] for x in row["heldout_banks"]
                    ),
                    heldout_sampling_and_posterior_seconds=sum(
                        x["sampling_seconds"] + x["posterior_seconds"]
                        for x in row["heldout_banks"]
                    ),
                )
                for row in diagnostics
            ],
        )
        csv("metric_stability.csv", metric)
    return diagnostics
