"""Known differentiable closed-loop dynamics and timed vanilla SGD screening."""

from dataclasses import dataclass
from itertools import product
from time import monotonic

import numpy as np
from scipy.stats import t as student

from .common import C, check_time, write
from .sampling import block_population, importance, make_blocks, moments

METHODS = (
    "uniform_ema",
    "euclidean_is_ema",
    "metric_is_ema",
    "random_blocks_ema",
    "euclidean_blocks_ema",
    "metric_blocks_ema",
)
REF = "diagnostic_full_batch_ema"


@dataclass
class System:
    name: str
    a: np.ndarray
    b: np.ndarray
    expert: np.ndarray
    x: np.ndarray
    u: np.ndarray
    m_init: np.ndarray
    eval_init: np.ndarray


def systems():
    rng = np.random.default_rng(C["oracle_training_data_seed"])
    n = C["oracle_n"]
    x = rng.normal(size=(n, 2))
    residual = rng.normal(scale=0.27, size=(n, 2))
    # Whitening only the fixed training states makes the negative control
    # roughly isotropic, without using evaluation feedback.
    chol = np.linalg.cholesky(x.T @ x / n)
    x = np.linalg.solve(chol, x.T).T
    metric_angles = np.arange(12) * (2 * np.pi / 12)
    metric_initial = np.column_stack([np.cos(metric_angles), np.sin(metric_angles)])
    rng2 = np.random.default_rng(662007)
    eval_initial = rng2.normal(size=(24, 2))
    matrices = (
        (
            "isotropic_negative",
            [[0.36, 0], [0, 0.36]],
            [[0.42, 0], [0, 0.42]],
            [[-0.25, 0], [0, -0.25]],
        ),
        (
            "ordinary",
            [[0.84, 0.13], [0, 0.62]],
            [[0.70, 0], [0, 0.70]],
            [[-0.52, -0.04], [-0.03, -0.40]],
        ),
        (
            "near_unstable",
            [[0.995, 0.20], [0, 0.83]],
            [[0.60, 0], [0, 0.72]],
            [[-0.60, -0.07], [-0.05, -0.43]],
        ),
    )
    return [
        System(
            name,
            np.array(a),
            np.array(b),
            np.array(k),
            x,
            x @ np.array(k).T + residual,
            metric_initial,
            eval_initial,
        )
        for name, a, b, k in matrices
    ]


def roll(a, b, k, initial, horizon):
    states = [initial]
    closed = a + b @ k
    for _ in range(horizon):
        states.append(states[-1] @ closed.T)
    return np.stack(states[1:])


def metric_with_jacobian(system, k):
    a, b, xs = system.a, system.b, system.m_init
    closed = a + b @ k
    jacs = []
    j = np.zeros((len(xs), 2, 4))
    for _ in range(C["oracle_horizon"]):
        injection = np.einsum("ar,ns->nars", b, xs).reshape(len(xs), 2, 4)
        j = np.einsum("ab,nbk->nak", closed, j) + injection
        jacs.append(j)
        xs = xs @ closed.T
    flat = np.asarray(jacs).reshape(-1, 4)
    return flat.T @ flat / (len(xs) * C["oracle_horizon"]), flat


def verify_metric(system):
    k = np.zeros((2, 2))
    _, jac = metric_with_jacobian(system, k)
    eps = 1e-6
    plus_minus = []
    for e in np.eye(4).reshape(4, 2, 2):
        values = [
            roll(
                system.a, system.b, k + s * eps * e, system.m_init, C["oracle_horizon"]
            ).ravel()
            for s in (1, -1)
        ]
        plus_minus.append((values[0] - values[1]) / (2 * eps))
    check = np.column_stack(plus_minus)
    np.testing.assert_allclose(jac, check, rtol=1e-5, atol=1e-6)
    return float(abs(jac - check).max())


def grad(x, u, k):
    return np.einsum("nr,ns->nrs", x @ k.T - u, x).reshape(-1, 4)


def evaluate(system, k, full=False):
    rollout = roll(system.a, system.b, k, system.eval_init, C["oracle_horizon"])
    actions = rollout @ k.T
    costs = (
        np.square(rollout).sum(axis=-1) + 0.02 * np.square(actions).sum(axis=-1)
    ).mean(axis=0)
    fail = (np.linalg.norm(rollout, axis=-1).max(axis=0) > 10) | (
        np.linalg.norm(rollout[-1], axis=-1) > 1.0
    )
    radius = float(np.abs(np.linalg.eigvals(system.a + system.b @ k)).max())
    stats = {
        "cost": float(costs.mean()),
        "failure_rate": float(fail.mean()),
        "spectral_radius": radius,
        "bc_loss": float(np.square(system.x @ k.T - system.u).sum(axis=1).mean() / 2),
    }
    if full:
        stats["episodes"] = [
            {"init_id": i, "cost": float(c), "failure": bool(f)}
            for i, (c, f) in enumerate(zip(costs, fail))
        ]
    return stats


def run_one(system, method, seed, lr, equal, deadline, *, detail=True):
    started = monotonic()
    timer = None if equal else started + C["oracle_seconds"]
    if timer is not None and timer > deadline:
        raise TimeoutError("Oracle timed allocation would exceed CPU stage ceiling")
    n, batch, max_steps = C["oracle_n"], C["oracle_batch"], C["oracle_equal_updates"]
    w = np.full(n, 1 / n)
    rng = np.random.default_rng(seed)
    organization = np.random.default_rng(seed + 77)
    k = np.zeros((2, 2))
    ema = k.copy()
    q, blocks = None, None
    details, charged, trace, picks = (
        [],
        dict(refresh_s=0.0, metric_s=0.0, update_s=0.0),
        [(0.0, 0, ema.copy())],
        np.zeros(n, dtype=int),
    )
    step = 0
    times = C["oracle_eval_every"]
    wall_marks = list(np.linspace(0, C["oracle_seconds"], max_steps // times + 1)[1:-1])
    pending = 0
    end_t = 0.0
    while step < max_steps if equal else monotonic() < timer:
        check_time(deadline)
        if step % C["oracle_refresh_every"] == 0 and method not in ("uniform_ema", REF):
            refstart = monotonic()
            if method.startswith("metric"):
                metr = metric_with_jacobian(system, k)[0]
                charged["metric_s"] += monotonic() - refstart
            else:
                metr = np.eye(4)
            gradstart = monotonic()
            # Random grouping requests no gradients or closed-loop geometry.
            gs = (
                np.zeros((n, 4))
                if method == "random_blocks_ema"
                else grad(system.x, system.u, k)
            )
            if "_is_" in method:
                q = importance(gs, w, metr, C["is_floor"])
            else:
                blocks = make_blocks(
                    gs,
                    w,
                    batch,
                    organization,
                    None if method == "random_blocks_ema" else metr,
                )
            charged["refresh_s"] += monotonic() - gradstart
            if detail:
                details.append(
                    (
                        step,
                        k.copy(),
                        None if q is None else q.copy(),
                        None if blocks is None else blocks.copy(),
                    )
                )
        now = monotonic()
        if timer is not None and now >= timer:
            break
        if method == REF:
            ix = np.arange(n)
        elif blocks is not None:
            ix = blocks[rng.integers(len(blocks))]
        elif q is not None:
            ix = rng.choice(n, size=batch, p=q)
        else:
            ix = rng.integers(n, size=batch)
        if blocks is not None and blocks.size != n:
            # Padded IDs have zero objective mass and a known probability as
            # members of the partition. Keep full block size in denominator.
            ix = ix[ix < n]
            gs = grad(system.x[ix], system.u[ix], k)
            update = ((blocks.size * w[ix])[:, None] * gs).sum(axis=0) / batch
        else:
            gs = grad(system.x[ix], system.u[ix], k)
            if q is not None:
                gs *= (w[ix] / q[ix])[:, None]
            update = gs.mean(axis=0)
        candidate = k - lr * update.reshape(2, 2)
        end = monotonic()
        charged["update_s"] += end - now
        next_ema = C["ema_decay"] * ema + (1 - C["ema_decay"]) * candidate
        t = monotonic() - started
        if timer is not None and t > C["oracle_seconds"]:
            break
        if equal:
            if (step + 1) % times == 0:
                trace.append((t, step + 1, next_ema.copy()))
        else:
            while pending < len(wall_marks) and t > wall_marks[pending]:
                if end_t > trace[-1][0]:
                    trace.append((end_t, step, ema.copy()))
                pending += 1
        k, ema, end_t = candidate, next_ema, t
        step += 1
        np.add.at(picks, ix, 1)
    algorithm_s = monotonic() - started
    if step and trace[-1][1] != step:
        trace.append((end_t, step, ema.copy()))
    start_eval = monotonic()
    rows = [
        {
            "available_s": t,
            "updates": step,
            "ema": e.tolist(),
            **evaluate(system, e, full=i in (0, len(trace) - 1)),
        }
        for i, (t, step, e) in enumerate(trace)
    ]
    if equal:
        auc = (
            sum(
                (b["cost"] + a["cost"]) * (b["updates"] - a["updates"]) / 2
                for a, b in zip(rows, rows[1:])
            )
            / max_steps
        )
    else:
        times = [r["available_s"] for r in rows] + [C["oracle_seconds"]]
        auc = (
            sum((hi - lo) * r["cost"] for lo, hi, r in zip(times, times[1:], rows))
            / C["oracle_seconds"]
        )
    eval_s = monotonic() - start_eval
    # Diagnostic moments are measured offline at actual refresh snapshots and
    # are neither available to algorithms nor put into the algorithm timer.
    offline = monotonic()
    records = []
    if detail:
        if not details:
            details = [(0, np.zeros((2, 2)), None, None), (step, k, None, None)]
        for at, old, qvec, partition in details:
            check_time(deadline)
            gs = grad(system.x, system.u, old)
            metr, _ = metric_with_jacobian(system, old)
            if partition is not None:
                estimates = block_population(gs, w, partition.size)[partition].mean(
                    axis=1
                )
                probs = np.full(len(estimates), 1 / len(estimates))
                draws = 1
            else:
                probs = w if qvec is None else qvec
                estimates = gs * (w / probs)[:, None]
                draws = 1 if method == REF else batch
            result = moments(estimates, probs, w @ gs, metr, draws)
            if method == REF:
                result = moments((w @ gs)[None, :], np.ones(1), w @ gs, metr)
            records.append(
                {
                    "step": at,
                    "parameter": old.tolist(),
                    "M": metr.tolist(),
                    "q": qvec.tolist() if qvec is not None else None,
                    "blocks": partition.tolist() if partition is not None else None,
                    "max_correction": float(max(w / probs))
                    if qvec is not None
                    else 1.0,
                    "ess_probability": float(1 / (probs @ probs)),
                    **result,
                }
            )
    return {
        "system": system.name,
        "method": method,
        "seed": seed,
        "lr": lr,
        "updates": step,
        "total_wall_s": algorithm_s,
        "costs": charged,
        "evaluation_s": eval_s,
        "offline_diagnostics_s": monotonic() - offline,
        "examples_seen": int(picks.sum()),
        "unique_examples_seen": int((picks > 0).sum()),
        "example_exposure_counts": picks.tolist(),
        "final_cost": rows[-1]["cost"],
        "failure_rate": rows[-1]["failure_rate"],
        "auc_cost": auc,
        "curve": rows,
    }, records


def differences(equal_runs, wall_runs):
    tests, gate = [], {}
    for candidate, equiv in (
        ("metric_is_ema", "euclidean_is_ema"),
        ("metric_blocks_ema", "euclidean_blocks_ema"),
    ):
        relevant = []
        for axis, runs in (("equal_updates", equal_runs), ("wall", wall_runs)):
            for system in systems():
                for baseline in ("uniform_ema", equiv):
                    aa = {
                        r["seed"]: r
                        for r in runs
                        if (r["system"], r["method"]) == (system.name, candidate)
                    }
                    bb = {
                        r["seed"]: r
                        for r in runs
                        if (r["system"], r["method"]) == (system.name, baseline)
                    }
                    seeds = sorted(aa.keys() & bb.keys())
                    d = np.array(
                        [
                            (bb[s]["auc_cost"] - aa[s]["auc_cost"]) / bb[s]["auc_cost"]
                            for s in seeds
                        ]
                    )
                    conf = float(
                        student.ppf(0.975, len(seeds) - 1)
                        * d.std(ddof=1)
                        / np.sqrt(len(seeds))
                    )
                    test = {
                        "axis": axis,
                        "system": system.name,
                        "candidate": candidate,
                        "baseline": baseline,
                        "seeds": seeds,
                        "positive_means_lower_cost": True,
                        "relative_auc_differences": d.tolist(),
                        "mean": float(d.mean()),
                        "paired_ci95": [float(d.mean() - conf), float(d.mean() + conf)],
                        "wins": int((d > 0).sum()),
                    }
                    tests.append(test)
                    if axis == "equal_updates":
                        relevant.append(test)

        def adequate(item):
            return (
                item["paired_ci95"][0] > 0
                and item["mean"] >= C["oracle_min_practical_relative"]
            )

        matches = [
            regime
            for regime in ("ordinary", "near_unstable")
            if all(adequate(t) for t in relevant if t["system"] == regime)
        ]
        negative_ok = all(
            t["mean"] > -C["oracle_negative_control_tolerance"]
            for t in relevant
            if t["system"] == "isotropic_negative"
        )
        wall_matches = [
            regime
            for regime in matches
            if all(
                t["mean"] >= 0
                for t in tests
                if t["axis"] == "wall"
                and t["candidate"] == candidate
                and t["system"] == regime
            )
        ]
        gate[candidate] = {
            "verdict": "PROCEED" if negative_ok and wall_matches else "STOP",
            "equal_updates_pass": matches,
            "wall_no_losses_in_passed_regimes": wall_matches,
            "negative_control_ok": negative_ok,
        }
    return tests, gate


def run_oracle(run_id, deadline):
    import gzip
    import hashlib
    import json
    from .common import OUT, read

    tasks = systems()
    design = [
        {
            "system": s.name,
            "A": s.a.tolist(),
            "B": s.b.tolist(),
            "expert_K": s.expert.tolist(),
            "training_x": s.x.tolist(),
            "training_actions": s.u.tolist(),
            "metric_initial": s.m_init.tolist(),
            "eval_initial": s.eval_init.tolist(),
            "jacobian_fd_max_error": verify_metric(s),
        }
        for s in tasks
    ]
    hashes = {
        row["system"]: {
            key: hashlib.sha256(np.asarray(value, dtype="<f8").tobytes()).hexdigest()
            for key, value in row.items()
            if key not in ("system", "jacobian_fd_max_error")
        }
        for row in design
    }
    manifest = read(f"provenance/{run_id}.json")
    write(
        "oracle_pre_run_data_manifest.json",
        {
            "run_id": run_id,
            "source_snapshot": manifest["snapshot"],
            "data_seed": C["oracle_training_data_seed"],
            "encoding": "float64 little-endian C order",
            "hashes_by_condition": hashes,
        },
    )
    write("oracle_design.json", {"run_id": run_id, "systems": design})
    lr_rows = []
    for lr, s, seed in product(C["oracle_lr_candidates"], tasks, C["oracle_dev_seeds"]):
        rec, _ = run_one(s, "uniform_ema", seed, lr, True, deadline, detail=False)
        lr_rows.append(
            {
                "lr": lr,
                "system": s.name,
                "seed": seed,
                "auc_cost": rec["auc_cost"],
                "total_wall_s": rec["total_wall_s"],
            }
        )
    score = {
        lr: float(np.mean([r["auc_cost"] for r in lr_rows if r["lr"] == lr]))
        for lr in C["oracle_lr_candidates"]
    }
    lr = min(score, key=lambda x: (score[x], x))
    write(
        "oracle_lr_development.json",
        {"run_id": run_id, "selected_lr": lr, "screen": lr_rows},
    )
    result = {
        "run_id": run_id,
        "status": "IN_PROGRESS",
        "equal_updates": [],
        "wall": [],
        "full_batch_reference": [],
    }
    details = []
    methodology = [
        ("equal_updates", True, METHODS),
        ("wall", False, METHODS),
        ("full_batch_reference", True, (REF,)),
    ]
    try:
        for label, equal, methods in methodology:
            for s, seed in product(tasks, C["oracle_screen_seeds"]):
                # Paired seeds with cyclic method order to avoid always timing
                # a particular method at the same point in the sweep.
                cut = seed % len(methods)
                for method in methods[cut:] + methods[:cut]:
                    rec, audit = run_one(s, method, seed, lr, equal, deadline)
                    result[label].append(rec)
                    details.append(
                        {
                            "axis": label,
                            "system": s.name,
                            "seed": seed,
                            "method": method,
                            "refreshes": audit,
                        }
                    )
            print(f"oracle {label}: {len(result[label])} runs", flush=True)
        result["paired"], result["gate"] = differences(
            result["equal_updates"], result["wall"]
        )
        result["status"] = "COMPLETE"
    except TimeoutError as exc:
        result.update(status="BUDGET_UNDERPOWERED", error=str(exc))
    finally:
        # Write large but compressible trajectories and actual discrete sampling
        # distributions without changing their precision.
        for name, val in (("oracle_raw", result), ("oracle_sampling_audit", details)):
            path = OUT / f"{name}.json.gz"
            path.write_bytes(
                gzip.compress(
                    json.dumps(val, separators=(",", ":"), allow_nan=False).encode(),
                    mtime=0,
                )
            )
        write(
            "oracle_gate.json",
            {
                "run_id": run_id,
                "status": result["status"],
                "gate": result.get("gate", {}),
                "paired": result.get("paired", []),
            },
        )
    return result
