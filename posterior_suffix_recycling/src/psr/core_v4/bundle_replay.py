"""Data-group allocations from charged clones and resets on a fixed replay pool."""

from copy import deepcopy
from itertools import product
from time import perf_counter

import numpy as np

from .common import C, digest

P = C["R3"]
PROBE_METHODS = {
    "bundle",
    "local_progress",
    "one_step_terminal",
    "lowest_success",
    "probe_balanced",
}
POINTS = tuple(P["clones_points"])
STAGES = 3


def allocate(curves, budget):
    """Knapsack over admissible stage points, retaining zero as an option."""
    dp = {0: (0.0, [])}
    for curve in curves:
        candidates = {}
        for used, (score, allocation) in dp.items():
            for n, p in curve.items():
                if used + n > budget:
                    continue
                value = score + np.log(p) if p > 0 else -float("inf")
                previous = candidates.get(used + n)
                if previous is None or value > previous[0]:
                    candidates[used + n] = (value, [*allocation, n])
        dp = candidates
    chosen = max(dp, key=lambda n: (dp[n][0], n))
    return dp[chosen]


def scalar_learner(allocation):
    theta = np.zeros(len(allocation))
    for j, n in enumerate(allocation):
        for _ in range(n):
            theta[j] -= 0.5 * (theta[j] - 1)
    return theta, bool(np.all(np.abs(theta - 1) <= 0.25))


def spec_scene(scene):
    return {
        "independent": ([0.27, 0.27, 0.27], 0.0, 0.0, 0.0, False, False),
        "heterogeneous": ([0.18, 0.36, 0.51], 0.0, 0.0, 0.0, False, False),
        "no_complement": ([0.3, 0.3, 0.3], 0.0, 0.0, 0.0, True, False),
        "transfer": ([0.2, 0.32, 0.43], 0.7, 0.0, 0.0, False, False),
        "interference": ([0.2, 0.32, 0.43], -0.9, 0.0, 0.0, False, False),
        "group_error": ([0.2, 0.32, 0.43], 0.35, 0.0, 0.33, False, False),
        "unseen_shift": ([0.16, 0.38, 0.50], 0.2, 0.85, 0.25, False, False),
        "unseen_recovery": ([0.20, 0.30, 0.52], -0.65, 0.6, 0.30, False, True),
    }[scene]


def feature(stage, entry, share):
    result = np.zeros(5)
    result[stage] = 1.0
    result[3] = abs(share) if share >= 0 or stage != 1 else share
    result[4] = entry * 0.5
    return result


class Learner:
    def __init__(self, spec):
        self.spec = spec
        (
            self.tols,
            self.share,
            self.shift,
            self.error,
            self.no_complement,
            self.recovery,
        ) = spec_scene(spec.scene)
        self.gen = np.random.default_rng(spec.train_seed)
        pool = np.random.default_rng(spec.train_seed + 61)
        self.theta = np.zeros(5)
        self.uses = np.zeros(6, dtype=int)
        self.logs = []
        self.last_schedule = []
        self.round_index = 0
        self.counts = {
            "updates": 0,
            "clone_updates": 0,
            "probe_steps": 0,
            "resets": 0,
            "selection_seconds": 0.0,
        }
        self.demo = []
        observed = []
        # Three primary pools, one exact duplicate, one irrelevant and one mixed pool.
        for group in range(6):
            stage = group if group < 3 else 0 if group == 3 else group % 3
            if group == 3:
                self.demo.append(deepcopy(self.demo[0]))
                observed.append(observed[0])
                continue
            entries = pool.normal(0.0, 0.4, P["replay_pool_size"])
            stages = np.full(len(entries), stage)
            if group == 5:
                stages = pool.integers(0, STAGES, len(entries))
            x = np.asarray([feature(s, e, self.share) for s, e in zip(stages, entries)])
            y = 1 + 0.12 * entries + pool.normal(0, 0.025, len(entries))
            if group == 4:
                x = np.asarray([feature(stage, e, self.share) for e in entries])
                y = pool.normal(0.0, 0.06, len(entries))
            proxies = np.where(
                pool.random(len(entries)) < self.error, (stages + 1) % STAGES, stages
            )
            observed.append(int(np.bincount(proxies, minlength=3).argmax()))
            self.demo.append(
                dict(x=x, y=y, entries=entries, stages=stages, proxy=proxies)
            )
        self.observed = np.asarray(observed)
        self.calibration_seed = spec.train_seed + 7000
        self.initialization = dict(
            scene=spec.scene,
            pool_fingerprint=digest(
                [{k: v.tolist() for k, v in r.items()} for r in self.demo]
            ),
            evaluation_pool=digest([spec.eval_seed, P["evaluation_episodes"]]),
            proxy_groups=self.observed.tolist(),
            demo_rows_per_group=P["replay_pool_size"],
            static_pool=True,
            no_new_expert_labels=True,
            entrance_shift=self.shift,
        )

    def gradient(self, theta, group, indices):
        g = self.demo[group]
        x, y = g["x"][indices], g["y"][indices]
        return x.T @ (x @ theta - y) / len(indices)

    def success_prob(self, theta, stage, entry):
        err = abs(
            theta[stage]
            + (self.share if self.share < 0 and stage == 1 else abs(self.share))
            * theta[3]
            + np.asarray(entry) * 0.5 * theta[4]
            - (1 + 0.12 * entry)
        )
        return 1 / (1 + np.exp(np.clip((err - self.tols[stage]) * 13, -40, 40)))

    def stage_probe(self, theta, group, indices, uniforms):
        trace = self.demo[group]
        wins = 0
        for index, u in zip(indices, uniforms):
            # The environment receives a saved reset state. Selection sees the
            # returned success bit, not the simulator's stage or tolerance.
            wins += u < self.success_prob(
                theta, int(trace["stages"][index]), trace["entries"][index]
            )
        return (wins + 0.5) / (len(indices) + 1.0)

    def terminal_probe(self, theta, entries, uniforms):
        score = 0.0
        for entry, coins in zip(entries, uniforms):
            score += all(
                coins[s] < self.success_prob(theta, s, entry) for s in range(STAGES)
            )
        return (score + 0.5) / (len(entries) + 1)

    def clone_and_probe(self):
        cfg = P
        start = perf_counter()
        curves = []
        influence = []
        g = np.random.default_rng(self.calibration_seed + 100 * self.round_index)
        entries = self.demo[0]["entries"][
            g.integers(0, cfg["replay_pool_size"], cfg["stage_probe_replicates"])
        ]
        coins = g.random((cfg["stage_probe_replicates"], STAGES))
        reference = (
            self.terminal_probe(self.theta, entries, coins)
            if self.spec.method == "one_step_terminal"
            else None
        )
        for group in range(len(self.demo)):
            theta = self.theta.copy()
            probe_index = g.integers(
                0, cfg["replay_pool_size"], cfg["stage_probe_replicates"]
            )
            probe_uniform = g.random(len(probe_index))
            curve = {}
            for n in range(max(POINTS) + 1):
                if n in POINTS:
                    curve[n] = self.stage_probe(
                        theta, group, probe_index, probe_uniform
                    )
                if n == 1 and reference is not None:
                    influence.append(
                        self.terminal_probe(theta, entries, coins) - reference
                    )
                if n < max(POINTS):
                    ix = g.integers(0, cfg["replay_pool_size"], 8)
                    theta -= 0.32 * self.gradient(theta, group, ix)
            curves.append(curve)
        extra = 1 + len(self.demo) if reference is not None else 0
        n = cfg["stage_probe_replicates"]
        self.counts["clone_updates"] += len(self.demo) * max(POINTS)
        self.counts["probe_steps"] += (
            len(self.demo) * len(POINTS) * n + extra * n * STAGES
        )
        self.counts["resets"] += len(self.demo) * len(POINTS) * n + extra * n
        self.counts["selection_seconds"] += perf_counter() - start
        return curves, influence

    def coverage(self):
        return [
            [i for i, k in enumerate(self.observed) if k == stage]
            for stage in range(STAGES)
        ]

    def balanced(self, n):
        groups = [g for g in self.coverage() if g]
        return [
            min(groups[i % len(groups)], key=lambda j: self.uses[j]) for i in range(n)
        ]

    def selection(self, n):
        mode = self.spec.method
        if mode == "uniform":
            return [(self.counts["updates"] + i) % len(self.demo) for i in range(n)]
        if mode == "structural_coverage":
            return self.balanced(n)
        if mode == "bc_loss":
            losses = [np.mean((g["x"] @ self.theta - g["y"]) ** 2) for g in self.demo]
            return [int(np.argmax(losses))] * n
        curves, influence = self.clone_and_probe()
        groups = [g for g in self.coverage() if g]
        if mode == "one_step_terminal":
            return [int(np.argmax(influence))] * n
        if mode == "local_progress":
            return [int(np.argmax([c[2] - c[0] for c in curves]))] * n
        if mode == "lowest_success":
            return [min((i for g in groups for i in g), key=lambda i: curves[i][0])] * n
        if mode == "probe_balanced":
            return self.balanced(n)
        chosen = [max(g, key=lambda i: sum(curves[i].values())) for g in groups]
        begin = perf_counter()
        val, plan = allocate([curves[g] for g in chosen], n)
        self.counts["selection_seconds"] += perf_counter() - begin
        # Fixed interleaving in proxy-stage order. Only counts are optimized.
        left = list(plan)
        schedule = []
        while any(left):
            for i, g in enumerate(chosen):
                if left[i]:
                    schedule.append(g)
                    left[i] -= 1
        schedule.extend(self.balanced(n - len(schedule)))
        self.logs.append(
            dict(
                round=self.round_index,
                curves=curves,
                selected=chosen,
                allocation=plan,
                predicted_log_product=float(val),
                schedule=schedule,
                laplace_half_counts=True,
            )
        )
        return schedule

    def round_cost(self):
        n = P["round_updates"]
        if self.spec.method not in PROBE_METHODS:
            return n
        groups = len(self.demo)
        probes = groups * len(POINTS) * P["stage_probe_replicates"]
        extra = (
            (groups + 1) * P["stage_probe_replicates"] * (STAGES + 1)
            if self.spec.method == "one_step_terminal"
            else 0
        )
        return n + groups * max(POINTS) + 2 * probes + extra

    def update(self, limit):
        n = P["round_updates"]
        cost = self.round_cost()
        before = self.counts.copy()
        if limit >= cost:
            start = perf_counter()
            schedule = self.selection(n)
            self.counts["selection_seconds"] += (
                perf_counter()
                - start
                - (self.counts["selection_seconds"] - before["selection_seconds"])
            )
            self.last_schedule = schedule
            self.round_index += 1
        else:
            if self.spec.method in PROBE_METHODS:
                return 0, {}
            schedule = self.selection(limit)
        for group in schedule:
            ix = self.gen.integers(0, P["replay_pool_size"], 8)
            self.theta -= 0.32 * self.gradient(self.theta, group, ix)
            self.uses[group] += 1
            self.counts["updates"] += 1
        diff = {k: self.counts[k] - before[k] for k in before}
        consumed = sum(
            diff[k] for k in ("updates", "clone_updates", "probe_steps", "resets")
        )
        if consumed > limit:
            raise ValueError(f"exceeded bundle total cost: {consumed} > {limit}")
        return consumed, diff

    def observe(self):
        g = np.random.default_rng(self.spec.eval_seed)
        n = P["evaluation_episodes"]
        entries = g.normal(self.shift, 0.5, (n, STAGES))
        coins = g.random((n, STAGES, 2))
        initial = g.integers(0, STAGES, n)
        sign = np.ones(STAGES) * abs(self.share)
        if self.share < 0:
            sign[1] = self.share
        actions = (
            self.theta[:STAGES] + sign * self.theta[3] + entries * 0.5 * self.theta[4]
        )
        error = np.abs(actions - (1 + 0.12 * entries))
        probs = 1 / (1 + np.exp(np.clip((error - np.asarray(self.tols)) * 13, -40, 40)))
        passed = coins[:, :, 0] < probs
        if self.recovery:
            passed[:, 1] |= coins[:, 1, 1] < 0.65 * self.success_prob(
                self.theta, 1, entries[:, 1] + 0.3
            )
        complete = (
            passed[np.arange(n), initial] if self.no_complement else passed.all(1)
        )
        score = float(complete.mean())
        return {
            "return": score,
            "success": score,
            "sgd_updates": self.counts["updates"],
            "training_probe_steps": self.counts["probe_steps"],
            "training_resets": self.counts["resets"],
            "clone_updates": self.counts["clone_updates"],
        }

    def snapshot(self):
        return deepcopy(
            {k: v for k, v in vars(self).items() if k not in ("logs", "demo")}
        ), len(self.logs)

    def restore(self, state):
        vars(self).update(state[0])
        del self.logs[state[1] :]


def exact_allocation():
    values = []
    for n in product(range(5), repeat=2):
        if sum(n) == 4:
            theta, success = scalar_learner(n)
            values.append(dict(allocation=n, theta=theta.tolist(), success=success))
    return values
