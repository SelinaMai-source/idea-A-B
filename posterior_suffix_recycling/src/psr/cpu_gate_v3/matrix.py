"""Local worker orchestration with deterministic run definitions."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing as mp
import time

from .common import C, cpu
from .runner import Run, run


def item(args):
    index, spec, deadline = args
    if time.time() > deadline:
        raise TimeoutError(f"CPU budget exhausted before {spec.key}")
    result = run(spec)
    print(
        f"{result['status']} {spec.key} lr={spec.lr:g} radius={spec.radius:g} "
        f"{spec.backend} msec={1000*result['training_seconds']:.1f} "
        f"auc={result['auc']} {result['error'] or ''}",
        flush=True,
    )
    if result["status"] == "INCOMPLETE":
        raise InterruptedError(f"Run checkpointed: {result['id']}")
    return index, result


def matrix(specs, deadline, workers=None):
    workers = C["workers"] if workers is None else workers
    jobs = [(i, s, deadline) for i, s in enumerate(specs)]
    if workers == 1:
        return [item(j)[1] for j in jobs]
    ctx = mp.get_context("spawn")
    executor = ProcessPoolExecutor(workers, mp_context=ctx, initializer=cpu)
    outstanding = set()
    inputs = iter(jobs)
    done = []
    try:
        for job in inputs:
            outstanding.add(executor.submit(item, job))
            if len(outstanding) == workers:
                complete, outstanding = wait(outstanding, return_when=FIRST_COMPLETED)
                done.extend(f.result() for f in complete)
        done.extend(f.result() for f in outstanding)
    finally:
        # Keep at most one experiment per worker in flight. On user interrupt,
        # retain their durable checkpoints and let those jobs finish cleanly.
        executor.shutdown(wait=True, cancel_futures=True)
    return [result for _, result in sorted(done)]


def p1_specs():
    from .p1 import METHODS

    specs = []
    for task in ("LinearContext", "LinearSequence"):
        for method in METHODS:
            is_trust = method.startswith(("joint_KL", "posterior_bound"))
            choices = C["radii"] if is_trust else (0.004, 0.012)
            for value in choices:
                for seed in C["p1_seeds"]:
                    specs.append(
                        Run(
                            "p1",
                            task,
                            method,
                            seed,
                            C["p1_eval_seed"],
                            C["p1_budget"],
                            lr=0.004 if is_trust else value,
                            radius=value if is_trust else 0.01,
                            backend="exact_iid_U"
                            if is_trust and method != "joint_KL_M1"
                            else "global_1",
                        )
                    )
    return specs
