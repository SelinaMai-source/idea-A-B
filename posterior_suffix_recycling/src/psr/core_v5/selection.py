"""Costed finite updates, success response, and grouped finite metagradients."""

from collections import defaultdict
from contextlib import contextmanager
from itertools import combinations
from math import log
from time import monotonic

import numpy as np
from scipy.optimize import brentq
from scipy.special import rel_entr

from .bc import RolloutTimeout, clone_trainer
from .common import C


class Ledger:
    def __init__(self, seconds):
        self.start = monotonic()
        self.deadline = self.start + seconds
        self.cost = defaultdict(float)
        self.count = defaultdict(int)
        self.partial_probe = []

    def guard(self):
        if monotonic() >= self.deadline:
            raise TimeoutError("Algorithm budget reached")

    @contextmanager
    def time(self, name):
        start = monotonic()
        try:
            self.guard()
            yield
        finally:
            self.cost[name] += monotonic() - start

    def elapsed(self):
        return monotonic() - self.start


class Trials:
    """Simulator-facing selection backend, with access to the probe bank only."""

    def __init__(self, data, state, device, probe, ledger):
        if probe.kind != "probe":
            raise ValueError("Selector requires a probe-only capability")
        self.data, self.state, self.device, self.probe, self.ledger = (
            data,
            state,
            device,
            probe,
            ledger,
        )
        self.uniform = np.full(len(data.tasks), 1 / len(data.tasks))

    @contextmanager
    def model(self, state=None):
        with self.ledger.time("clone_restore"):
            trainer = clone_trainer(
                self.data, self.state if state is None else state, self.device
            )
            trainer.synchronize()
            self.ledger.count["restores"] += 1
        handle = [trainer]
        del trainer
        try:
            yield handle
        finally:
            del handle[:]

    def train(self, trainer, mixture, *, main=False, weighted=False, split="train"):
        category = "main_updates" if main else "clone_updates"
        with self.ledger.time(category):
            for _ in range(C["K"]):
                self.ledger.guard()
                trainer.update(mixture, split, weighted=weighted, log_order=main)
                self.ledger.count[category] += 1
            trainer.synchronize()

    def branch(self, mixture):
        with self.model() as model:
            self.train(model[0], mixture)
            with self.ledger.time("clone_snapshot"):
                return model[0].snapshot()

    def episodes(self, state, ids):
        with self.model(state) as model:
            with self.ledger.time("probe_rollout_including_reset"):
                rows = []
                try:
                    rows = self.probe.rollout(model[0], ids, self.ledger.deadline)
                    return rows
                except RolloutTimeout as exc:
                    rows = exc.completed
                    self.ledger.partial_probe.extend(rows)
                    raise
                finally:
                    self.ledger.count["probe_episodes_completed"] += len(rows)
                    self.ledger.cost["probe_reset_subset_seconds"] += sum(
                        r["reset_seconds"] for r in rows
                    )

    def proxy_loss(self, mixture):
        with self.model() as model:
            self.train(model[0], mixture, weighted=True)
            with self.ledger.time("validation_scoring"):
                return float(model[0].validation().mean())


def outcomes(rows):
    return {(r["task"], r["reset_id"]): r["success"] for r in rows}


def task_means(rows, tasks):
    return np.array(
        [np.mean([r["success"] for r in rows if r["task"] == t]) for t in tasks]
    )


def exponential_weights(weights, direction, eta):
    logits = np.log(weights) + eta * direction
    p = np.exp(logits - logits.max())
    return p / p.sum()


def aioli_success(trials, prior, ids, single_states=None):
    """Online linear success response; rows are target tasks, columns data groups."""
    tasks = trials.data.tasks
    base_rows = trials.episodes(trials.state, ids)
    base = task_means(base_rows, tasks)
    pure = np.eye(len(tasks))
    columns = []
    rows_by_group = []
    for i in range(len(tasks)):
        state = trials.branch(pure[i]) if single_states is None else single_states[i]
        rows = trials.episodes(state, ids)
        columns.append(task_means(rows, tasks) - base)
        rows_by_group.append(rows)
    with trials.ledger.time("response_scoring"):
        response = np.column_stack(columns)
        mixture = exponential_weights(
            prior, response.mean(axis=0), C["adapted_aioli_step"]
        )
    return mixture, {
        "response": response.tolist(),
        "base": base.tolist(),
        "ids": ids,
        "base_episodes": base_rows,
        "pure_group_episodes": rows_by_group,
    }


def centered_group_metagradient(value, uniform, epsilon):
    return np.array(
        [
            (
                value(uniform + epsilon * (e - uniform))
                - value(uniform - epsilon * (e - uniform))
            )
            / (2 * epsilon)
            for e in np.eye(len(uniform))
        ]
    )


def datamil_group_meta(trials):
    """Grouped finite-difference metagradient of held-out BC and top-group selection."""
    deriv = centered_group_metagradient(
        trials.proxy_loss, trials.uniform, C["finite_weight_epsilon"]
    )
    with trials.ledger.time("response_scoring"):
        order = sorted(range(len(deriv)), key=lambda i: (deriv[i], i))
        keep = order[: max(1, int(np.ceil(len(deriv) / 2)))]
        mixture = np.zeros(len(deriv))
        mixture[keep] = 1 / len(keep)
    return mixture, {
        "validation_group_loss_derivative": deriv.tolist(),
        "selected_groups": keep,
    }


def bounded_interval(diffs, alpha):
    """Fixed-look Hoeffding-Chernoff bound for independent outcomes in [-1,1]."""
    n = len(diffs)
    p = (float(np.mean(diffs)) + 1) / 2
    eps = np.finfo(float).eps
    threshold = log(2 / alpha) / n

    def distance(q):
        return rel_entr(p, q) + rel_entr(1 - p, 1 - q) - threshold

    lo = brentq(distance, eps, p) if p > eps and distance(eps) > 0 else 0.0
    hi = brentq(distance, p, 1 - eps) if p < 1 - eps and distance(1 - eps) > 0 else 1.0
    return (2 * lo - 1, 2 * hi - 1)


def paired(left, right):
    keys = sorted(left.keys() & right.keys())
    return np.array([left[key] - right[key] for key in keys])


def assess(results, active, alpha):
    bounds = {}
    for i, j in combinations(active, 2):
        diffs = paired(results[i], results[j])
        lo, hi = bounded_interval(diffs, alpha)
        bounds[i, j] = (lo, hi)
        bounds[j, i] = (-hi, -lo)
    return bounds


def finite_selector(trials, prior, ids):
    calibration = C["calibration_per_task"]
    aioli, response = aioli_success(trials, prior, ids[:calibration])
    datamil, influence = datamil_group_meta(trials)
    alt = C["alternatives"] if len(trials.uniform) == 3 else []
    proposals = [
        ("uniform", trials.uniform),
        ("aioli_success_adapted", aioli),
        ("datamil_group_meta_adapted", datamil),
        *[(f"alternative_{i + 1}", np.asarray(w)) for i, w in enumerate(alt)],
    ]
    candidates = []
    for label, mixture in proposals:
        if not any(np.allclose(mixture, w, atol=1e-10, rtol=0) for _, w in candidates):
            candidates.append((label, mixture))
    if len(candidates) == 1:
        return (
            trials.uniform,
            {"chosen": "uniform", "reason": "all mixtures identical"},
            aioli,
        )
    states = [trials.branch(w) for _, w in candidates]
    active = list(range(len(states)))
    results = [dict() for _ in states]
    raw = [[] for _ in states]
    looks = []
    cursor = calibration
    tol = C["selection_tolerance"]
    alpha = C["alpha_total"] / (
        len(C["selection_rollout_batches"])
        * max(1, len(states) * (len(states) - 1) / 2)
    )
    preferred = 0
    reason = "insufficient separation"
    for size in C["selection_rollout_batches"]:
        block = ids[cursor : cursor + size]
        if len(block) != size:
            raise ValueError("Probe bank too small for the prespecified looks")
        cursor += size
        for i in active:
            rows = trials.episodes(states[i], block)
            raw[i].extend(rows)
            results[i].update(outcomes(rows))
        with trials.ledger.time("response_scoring"):
            leader = max(
                active, key=lambda i: (sum(results[i].values()) / len(results[i]), -i)
            )
            bounds = assess(results, active, alpha)
            looks.append(
                {
                    "ids": block,
                    "active": [candidates[i][0] for i in active],
                    "pair_intervals": {
                        f"{candidates[i][0]} / {candidates[j][0]}": bounds[i, j]
                        for i, j in combinations(active, 2)
                    },
                }
            )
            if (
                leader != 0
                and bounds[leader, 0][0] > tol
                and all(bounds[leader, i][0] >= -tol for i in active if i != leader)
            ):
                preferred, reason = (
                    leader,
                    "positive versus fallback and not materially worse than contenders",
                )
                break
            active = [
                i
                for i in active
                if i == leader or i == 0 or bounds[i, leader][1] >= -tol
            ]
            if active == [0]:
                reason = "no contender can beat fallback"
                break
    return (
        candidates[preferred][1],
        {
            "chosen": candidates[preferred][0],
            "reason": reason,
            "looks": looks,
            "episodes": {label: rows for (label, _), rows in zip(candidates, raw)},
            "mixtures": {label: w.tolist() for label, w in candidates},
            "aioli": response,
            "datamil": influence,
        },
        aioli,
    )


def mechanism(trials, ids, persist=None):
    """Seven fixed arms for three tasks; calibration and audit use different resets."""
    n = len(trials.uniform)
    pure = list(np.eye(n))
    bands = [
        *(np.eye(n)[i] * 0.5 + np.eye(n)[j] * 0.5 for i, j in combinations(range(n), 2))
    ]
    arms = [*pure, *bands, trials.uniform] if n > 2 else [*pure, trials.uniform]
    states = [trials.branch(mix) for mix in arms]
    k = C["calibration_per_task"]
    _, aioli = aioli_success(trials, trials.uniform, ids[:k], states[:n])
    _, dmil = datamil_group_meta(trials)
    with trials.model() as current:
        with trials.ledger.time("validation_scoring"):
            one_step_loss = []
            for mix in arms:
                current[0].restore(trials.state)
                current[0].update(mix, log_order=False)
                trials.ledger.count["one_step_proxy_updates"] += 1
                one_step_loss.append(-float(current[0].validation().mean()))
    response = np.asarray(aioli["response"]).mean(axis=0)
    meta = -np.asarray(dmil["validation_group_loss_derivative"])
    block = ids[k : k + C["selection_rollout_batches"][0]]
    out = []
    record = {
        "arms": out,
        "calibration_ids": ids[:k],
        "audit_ids": block,
        "aioli": aioli,
        "datamil": dmil,
    }
    if persist is not None:
        persist(record)
    for i, (mix, state) in enumerate(zip(arms, states)):
        rows = trials.episodes(state, block)
        out.append(
            {
                "mixture": mix.tolist(),
                "aioli_linear_score": float(mix @ response),
                "datamil_linear_score": float(mix @ meta),
                "one_step_bc_score": one_step_loss[i],
                "success_rate": float(np.mean(list(outcomes(rows).values()))),
                "episodes": rows,
            }
        )
        if persist is not None:
            persist(record)
    return record
