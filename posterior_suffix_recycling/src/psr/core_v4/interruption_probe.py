"""Reactive stopping with a common frozen contact-chain generator."""

from copy import deepcopy
from itertools import product
from time import perf_counter
import math

import numpy as np

from .common import C, digest

P = C["R2"]
G = P["gamma"]
REPLAN, CONTINUE = 0, 1
COLS = (
    "episode",
    "t",
    "goal",
    "pending_action",
    "age",
    "realized_M",
    "q",
    "eta",
    "continue_propensity",
    "meta_action",
    "primitive_action",
    "physical_reward",
    "penalized_reward",
    "generation_seconds",
    "new_M",
    "new_chunk_action",
    "backbone_version",
    "target_continue",
)
BACKBONE = "contact_generator_v1"
ACTIONS = np.arange(16)


def likelihood(q, mandatory, eta_history, age, eta):
    """Marginalize the latent mandatory length using only observed survival."""
    if age == 0 or age == max(mandatory):
        return 0.0, 1.0, 1.0, list(q)
    survive = np.array(
        [math.prod(eta_history[m - 1 : age - 1]) if m < age else 1.0 for m in mandatory]
    )
    current = float(q @ survive)
    continuation = np.array([1.0 if m > age else eta for m in mandatory])
    joint = float(q @ (survive * continuation))
    if current <= 0:
        raise ValueError("No support for the observed prefix")
    return joint / current, current, joint, (q * survive / current).tolist()


def dr_reverse(rows, gamma=G):
    """Full episodes and an unmodified, fixed target policy."""
    d = 0.0
    for reward, h, b, a, qc, qr in reversed(rows):
        v = (1 - h) * qr + h * qc
        behavior = b if a == CONTINUE else 1 - b
        target = h if a == CONTINUE else 1 - h
        if behavior <= 0 and target > 0:
            raise ValueError("Target action outside behavior support")
        rho = target / behavior if behavior else 0.0
        d = v + rho * (reward + gamma * d - (qc if a == CONTINUE else qr))
    return d


def frozen_plan(goal, h, generator):
    action = int(goal) ^ int(generator.random() < 0.06)
    # This lightweight contact model emits all H actions through one call.
    return np.full(h, action, dtype=np.int8)


def generation_cost(h, samples=2400):
    g = np.random.default_rng(781222 + h)
    t = perf_counter()
    for i in range(samples):
        frozen_plan(i % 2, h, g)
    return (perf_counter() - t) / samples


def scene_spec(scene):
    return {
        "contact8": (8, (4, 9, 15, 20), 0.53, 0.08),
        "no_disturbance8": (8, (), 0.0, 0.0),
        "shift8": (8, (1, 7, 13, 21), 0.80, 0.16),
        "contact16": (16, (5, 12, 17), 0.55, 0.08),
        "unseen_contact16": (16, (3, 8, 14, 19, 22), 0.75, 0.12),
    }[scene]


def choose_q(mandatory, v):
    prior = np.full(len(mandatory), 1 / len(mandatory))
    budget = float(prior @ mandatory)
    best = (float("inf"), prior)
    for q1, q2, q4 in product(range(1, 8), repeat=3):
        index = (q1, q2, q4, 10 - q1 - q2 - q4)
        if min(index) < 1:
            continue
        q = np.asarray(index, dtype=float) / 10
        if float(q @ mandatory) > budget + 1e-12:
            continue
        g = np.array([q[mandatory >= k].sum() for k in range(1, mandatory[-1] + 1)])
        objective = float(np.sum(v / g))
        if objective < best[0]:
            best = objective, q
    return best[1], budget, best[0]


class Learner:
    def __init__(self, spec, calibration):
        self.spec = spec
        self.h, self.hazards, self.strength, self.background = scene_spec(spec.scene)
        self.lengths = np.array([1, 2, 4, self.h])
        self.gen = np.random.default_rng(spec.train_seed)
        self.trial = 0
        self.generation_cost = calibration[str(self.h)]
        self.q = np.full(4, 0.25)
        shape = (P["episode_steps"], 2, 2, self.h + 1)
        self.values = np.zeros(shape + (2,))
        self.target = np.full(shape, 0.5)
        self.target[:, :, :, 0] = 0
        self.target[:, :, :, self.h] = 0
        self.q_notes = []
        self.logs = []
        self.calibration = []
        self.total_calls = 0
        self.total_physical = 0.0
        self.initialization = dict(
            scene=spec.scene,
            H=self.h,
            expected_mandatory_budget=float(self.q @ self.lengths),
            hazard_steps=self.hazards,
            hazard_probability=self.strength,
            generation_seconds=self.generation_cost,
            generator=BACKBONE,
            eval_pool=digest([spec.eval_seed, P["evaluation_episodes"]]),
        )

    def policy_continue(self, state, random_k):
        method = self.spec.method
        age = state[-1]
        if age in (0, self.h):
            return 0.0
        if self.spec.fixed_k > 0:
            return float(age < self.spec.fixed_k)
        if method == "random_prefix":
            return float(age < random_k)
        return self.target[state]

    def eta(self, goal, action):
        return 0.83 if action == goal else 0.24

    def episode(self, g, training):
        env_seed, plan_seed, policy_seed = g.integers(0, 2**32, size=3)
        env_rng = np.random.default_rng(env_seed)
        plan_rng = np.random.default_rng(plan_seed)
        g = np.random.default_rng(policy_seed)
        goal = int(env_rng.integers(2))
        pending = 0
        age = 0
        m = 1
        history = []
        ids = []
        raw = []
        stats = dict(reward=0.0, physical=0.0, calls=0, gen_seconds=0.0, correct=0)
        random_k = 1
        relevant_q = self.q
        for t in range(P["episode_steps"]):
            state = (t, goal, pending, age)
            h = self.policy_continue(state, random_k)
            eta = self.eta(goal, pending)
            new_m = None
            new_act = None
            nuisance = (
                training
                and self.spec.fixed_k == 0
                and self.spec.method != "random_prefix"
            )
            if nuisance:
                b, _, _, _ = likelihood(relevant_q, self.lengths, history, age, eta)
                keep = age not in (0, self.h) and (age < m or g.random() < eta)
            else:
                b = h
                keep = bool(g.random() < h)
            elapsed = 0.0
            action = CONTINUE if keep else REPLAN
            executed = pending
            if not keep:
                stamp = perf_counter()
                chunk = frozen_plan(goal, self.h, plan_rng)
                elapsed = perf_counter() - stamp
                new_act = executed = int(chunk[0])
                new_m = int(g.choice(self.lengths, p=relevant_q)) if nuisance else None
                random_k = (
                    int(g.choice(self.lengths))
                    if self.spec.method == "random_prefix"
                    else 1
                )
                stats["calls"] += 1
                stats["gen_seconds"] += elapsed
            physical = 1.0 if executed == goal else -1.8
            penalty = P["lambda_cost"] * self.generation_cost if not keep else 0.0
            reward = physical - penalty
            stats["reward"] += G**t * reward
            stats["physical"] += physical
            stats["correct"] += executed == goal
            ids.append((state, action, reward, h, b))
            if training:
                raw.append(
                    (
                        self.trial,
                        t,
                        goal,
                        pending,
                        age,
                        m if age else None,
                        relevant_q.tolist() if nuisance else None,
                        eta,
                        b,
                        action,
                        executed,
                        physical,
                        reward,
                        elapsed,
                        new_m,
                        new_act,
                        BACKBONE,
                        h,
                    )
                )
            if keep:
                history.append(eta)
                age += 1
            else:
                history = []
                pending = executed
                age = 1
                m = new_m
            probability = self.strength if t in self.hazards else self.background
            if env_rng.random() < probability:
                goal = 1 - goal
        if training:
            self.logs.extend(raw)
            self.trial += 1
        return ids, stats

    def fit(self, episodes, mode):
        frozen = self.values.copy()
        for rows in episodes:
            use = 0.0
            updates = []
            for state, a, reward, h, b in reversed(rows):
                q = frozen[state]
                v = (1 - h) * q[REPLAN] + h * q[CONTINUE]
                target = reward + G * use
                observed = b if a == CONTINUE else 1 - b
                incoming = h if a == CONTINUE else 1 - h
                if observed <= 0:
                    raise ValueError("Observed action with zero marginal propensity")
                rho = incoming / observed
                residual = target - q[a]
                updates.append((state, a, target))
                if mode == "dr":
                    use = v + rho * residual
                elif mode == "retrace":
                    use = v + 0.9 * min(1.0, rho) * residual
                else:
                    use = v
            for s, a, v in reversed(updates):
                self.values[s][a] += 0.12 * (v - self.values[s][a])

    def improve(self):
        advantage = self.values[:, :, :, :, CONTINUE] - self.values[:, :, :, :, REPLAN]
        target = np.where(
            advantage > 0.08, 0.94, np.where(advantage < -0.08, 0.06, self.target)
        )
        self.target = 0.65 * self.target + 0.35 * target
        self.target[:, :, :, 0] = 0.0
        self.target[:, :, :, self.h] = 0.0

    def update(self, limit):
        m = self.spec.method
        count = min(P["episodes_per_update"], limit // P["episode_steps"])
        if not count:
            raise ValueError("Run budgets must contain complete contact episodes")
        if m == "coin_dr":
            self.q = np.array([1.0, 0.0, 0.0, 0.0])
        steps = []
        cost = []
        for _ in range(count):
            data, s = self.episode(self.gen, True)
            steps.append(data)
            cost.append(s)
        fixed = self.spec.fixed_k > 0 or m == "random_prefix"
        if not fixed:
            optimized = m.startswith("optimized")
            calibration = (
                optimized and len(self.calibration) < P["calibration_episodes"]
            )
            if calibration:
                if len(self.calibration) < P["calibration_episodes"] // 2:
                    self.fit(steps, "td")
                    self.improve()
                for ep in steps:
                    self.calibration.append(ep)
                if len(self.calibration) >= P["calibration_episodes"]:
                    # Second half is disjoint from the first half used to initialize residual calibration.
                    calibration_rows = self.calibration[len(self.calibration) // 2 :]
                    v = np.ones(self.h) * 0.05
                    by_age = [[] for _ in range(self.h)]
                    for ep in calibration_rows:
                        next_v = 0.0
                        for state, a, reward, h, _ in reversed(ep):
                            q = self.values[state]
                            residual = reward + G * next_v - q[a]
                            age = state[-1]
                            if 0 < age <= self.h:
                                by_age[age - 1].append(residual**2)
                            next_v = (1 - h) * q[0] + h * q[1]
                    for i, row in enumerate(by_age):
                        if row:
                            v[i] = np.mean(row)
                    self.q, b, obj = choose_q(self.lengths, v)
                    self.q_notes.append(
                        {
                            "q": self.q.tolist(),
                            "budget": b,
                            "objective": obj,
                            "v": v.tolist(),
                            "realized_calibration_episodes": len(self.calibration),
                        }
                    )
            else:
                mode = (
                    "retrace" if m == "retrace" else "dr" if m.endswith("_dr") else "td"
                )
                self.fit(steps, mode)
                self.improve()
        calls = sum(r["calls"] for r in cost)
        physical = sum(r["physical"] for r in cost)
        self.total_calls += calls
        self.total_physical += physical
        return count * P["episode_steps"], dict(
            generator_calls=calls,
            physical_reward=physical,
            generation_seconds=sum(r["gen_seconds"] for r in cost),
            probe_physical_return=physical if not fixed else 0.0,
            behavior_penalized_return=sum(r["reward"] for r in cost),
            calibration_episodes=count if not fixed and calibration else 0,
        )

    def observe(self):
        r = []
        for seed in range(
            self.spec.eval_seed, self.spec.eval_seed + P["evaluation_episodes"]
        ):
            _, stats = self.episode(np.random.default_rng(seed), False)
            r.append(stats)
        return {
            "return": float(np.mean([x["reward"] for x in r])),
            "physical_return": float(np.mean([x["physical"] for x in r])),
            "success": float(
                np.mean([x["correct"] >= 0.8 * P["episode_steps"] for x in r])
            ),
            "generator_calls": float(np.mean([x["calls"] for x in r])),
            "nfe": float(np.mean([x["calls"] for x in r])),
        }

    def snapshot(self):
        state = deepcopy(
            {
                key: value
                for key, value in vars(self).items()
                if key not in ("logs", "calibration")
            }
        )
        state["calibration"] = list(self.calibration)
        return state, len(self.logs)

    def restore(self, x):
        attr, length = x
        vars(self).update(attr)
        del self.logs[length:]
