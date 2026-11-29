"""Fingerprinted and resumable CPU-only rollouts."""

from dataclasses import asdict, dataclass
from functools import lru_cache
import copy
import json
import math
import os
import platform
import signal
import subprocess
from time import perf_counter

import numpy as np
import torch

from psr.cpu_gate.common import CKPT as BC_DIR
from psr.cpu_gate.common import TERMINAL, digest, rss_mb
from psr.cpu_gate.learn import atomic_save, build, collect, data_hash, update
from psr.cpu_gate.tasks import (
    Grid,
    contexts,
    demonstrations,
    grid_transitions,
    target,
    task_hash,
)
from psr.evaluation.robot import generate
from psr.samplers.strict import Chain
from psr.utils import ROOT, json_write, model_hash, sha256

from .components import Component, EffectDensity, METHODS, propose

OUT = ROOT / "results/cpu_gate_v2"
CHECKPOINTS = ROOT / "checkpoints/cpu_gate_v2"
BC_CHECKPOINTS = BC_DIR
PROTOCOL = ROOT / "configs/cpu_gate_v2/protocol.json"
C = json.loads(PROTOCOL.read_text())
BENCHMARK = "official-code-adapted small-task comparison"
NATIVE = {
    "dppo_adapted": "constant",
    "reinflow_adapted": "constant",
    "fpo_adapted": "linear",
}
CONTROLS = [TERMINAL, "global_0.15", "global_1", "action_1", "guide_full"]
CORE = [TERMINAL, "global_1", "guide_full", "fpo_adapted"]
E = ["shared_full", "shared_diag", "shared_rank4", "shared_rank8"]
F = ["prior_pool_M4", "prior_pool_M8"]
G = "terminal_effect_M1"


def configure_cpu():
    torch.set_num_threads(C["threads"])
    torch.set_num_interop_threads(1)


@dataclass(frozen=True)
class Run:
    task: str
    method: str
    seed: int
    lr: float
    schedule: str
    stage: str
    protocol: str
    budget: int
    K: int = C["K"]
    time_budget: float = 0.0
    eval_seed: int = C["development_eval_seed"]
    component: dict | None = None

    @property
    def label(self):
        return f"{self.stage}-{self.task}-{self.protocol}-{self.method}-K{self.K}-{self.seed}"


@lru_cache(maxsize=1)
def source_hash():
    package = ROOT / "src/psr"
    paths = [
        package / "cpu_gate_v2/runner.py",
        package / "cpu_gate_v2/components.py",
        *package.glob("algorithms/*.py"),
        *package.glob("models/*.py"),
        package / "cpu_gate/learn.py",
        package / "cpu_gate/common.py",
        package / "cpu_gate/tasks.py",
        package / "cpu_gate/posterior.py",
        package / "samplers/strict.py",
        package / "evaluation/robot.py",
        package / "envs/chunk.py",
        ROOT / "configs/cpu_gate_v1/protocol.json",
        ROOT / "third_party.lock.json",
        ROOT / "requirements.lock.txt",
    ]
    return digest({str(p.relative_to(ROOT)): sha256(p) for p in paths})


@lru_cache(maxsize=1)
def machine():
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    return dict(
        cpu=cpu,
        arch=platform.machine(),
        os=platform.platform(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
    )


@lru_cache(maxsize=1)
def demonstration_hash():
    return data_hash(demonstrations())


@lru_cache(maxsize=None)
def environment_hash(task):
    return task_hash(task)


def component(spec):
    if spec.component is not None:
        return Component(**spec.component)
    return METHODS.get(spec.method)


def fingerprint(spec, net, critic, bc, *, source=None, protocol=None):
    config = component(spec)
    protocol_settings = C if protocol is None else protocol
    return dict(
        run=asdict(spec),
        component=asdict(config) if config else None,
        source_sha256=source or source_hash(),
        protocol_sha256=digest(protocol_settings),
        settings=protocol_settings,
        machine=machine(),
        dataset_sha256=demonstration_hash() if bc else None,
        bc_sha256=sha256(bc) if bc else None,
        environment_sha256=environment_hash(spec.task),
        upstream_lock_sha256=sha256(ROOT / "third_party.lock.json"),
        initial_actor_sha256=model_hash(net),
        initial_critic_sha256=model_hash(critic),
        optimizer="Adam",
        critic_schedule="shared annealed actor rate"
        if spec.method == "fpo_adapted" and spec.protocol == "A"
        else "fixed",
        seed_offsets={
            "environment": 1,
            "rollout": 2,
            "optimization": 3,
            "posterior": 4,
            "calibration": 5,
            "eval_policy": 10000,
        },
        sampler={
            "dppo_adapted": {"kind": "DDPM", "D": 20, "ft": 10},
            "reinflow_adapted": {"kind": "ReinFlow", "L": 4, "std": [0.10, 0.24]},
            "fpo_adapted": {"kind": "stochastic initialization + ODE", "L": 10},
        }.get(
            spec.method, {"kind": "strict Gaussian", "L": C["L"], "sigma": C["sigma"]}
        ),
    )


def read_valid(path, fingerprint_value):
    payload = json.loads(path.read_text())
    if payload["fingerprint"] != fingerprint_value:
        raise ValueError(f"{path.name}: completed fingerprint mismatch")
    return payload


@lru_cache(maxsize=None)
def eval_positions(seed, episodes):
    return np.stack([Grid(seed + i).env.pos for i in range(episodes)])


@torch.no_grad()
def evaluate(net, spec, chain, final=False):
    rng = torch.Generator().manual_seed(spec.eval_seed + 10000)
    if spec.task == "T1":
        obs = contexts(
            C["T1_eval_contexts"], torch.Generator().manual_seed(spec.eval_seed)
        )
        raw, _ = generate(net, spec.method, obs, rng, chain)
        delta = raw[:, : chain.K].clamp(-1, 1) - target(obs)[:, None]
        return dict(reward=-delta.square().mean().item(), eval_count=len(obs))
    count = C["T2_final_episodes"] if final else C["T2_eval_episodes"]
    pos = eval_positions(spec.eval_seed, count).copy()
    positions, reward_table, done_table = grid_transitions()
    returns, success = np.zeros(count), np.zeros(count, dtype=bool)
    steps = np.zeros(count, dtype=int)
    active = np.arange(count)
    while len(active):
        obs = torch.tensor((pos[active] - 12).astype(np.float32) / 12)
        raw, _ = generate(net, spec.method, obs, rng, chain)
        moves = raw[:, : chain.K].clamp(-1, 1).round().long().numpy() + 1
        surviving = np.ones(len(active), dtype=bool)
        for k in range(chain.K):
            ix = active[surviving]
            x, y = pos[ix].T
            dx, dy = moves[surviving, k].T
            reached = done_table[x, y, dx, dy]
            returns[ix] += C["gamma"] ** steps[ix] * reward_table[x, y, dx, dy]
            pos[ix] = positions[x, y, dx, dy]
            steps[ix] += 1
            success[ix] |= reached
            surviving[surviving] = ~(reached | (steps[ix] >= C["grid_max_steps"]))
        active = active[surviving]
    return dict(
        discounted_return=float(returns.mean()),
        success=float(success.mean()),
        goal_steps=float(steps[success].mean()) if success.any() else None,
        eval_count=count,
    )


def lr_at(spec, interactions, elapsed):
    if spec.schedule == "constant":
        return spec.lr
    fraction = (
        elapsed / spec.time_budget if spec.time_budget else interactions / spec.budget
    )
    return spec.lr * max(0, 1 - fraction)


def add_diagnostics(totals, diag):
    for key, value in diag.items():
        if isinstance(value, (int, float)) and math.isfinite(value):
            values = totals.setdefault(key, [0, 0])
            values[0] += value
            values[1] += 1


def run(spec, *, stop_updates=None, durable_root=OUT, checkpoint_root=CHECKPOINTS):
    start = perf_counter()
    net, critic, bc = build(spec.task, spec.method, spec.seed)
    if bc:
        state = torch.load(bc, weights_only=False, map_location="cpu")
        if state["data_sha256"] != demonstration_hash():
            raise ValueError(f"BC data provenance mismatch for {bc.name}")
    meta = fingerprint(spec, net, critic, bc)
    key = digest(meta)
    identity = f"{spec.label}-{key[:20]}"
    durable = durable_root / "runs" / f"{identity}.json"
    checkpoint = checkpoint_root / f"{identity}.pt"
    if durable.exists():
        saved_result = read_valid(durable, key)
        if saved_result["status"] == "COMPLETE":
            return saved_result

    cfg = component(spec)
    chain = Chain(C["L"], spec.K, C["sigma"])
    density = (
        EffectDensity(chain, spec.task)
        if cfg and getattr(cfg, "kind", "").startswith("effect")
        else None
    )

    def proposal(chain, old, obs, trace, config, gen):
        return propose(
            chain,
            old,
            obs,
            trace,
            config,
            spec.task,
            gen["posterior"],
            gen["calibration"],
        )

    opt = torch.optim.Adam(net.parameters(), lr=spec.lr, betas=tuple(C["adam_betas"]))
    vopt = torch.optim.Adam(
        critic.parameters(), lr=C["critic_lr"], betas=tuple(C["adam_betas"])
    )
    gen = {
        name: torch.Generator().manual_seed(spec.seed + offset)
        for name, offset in meta["seed_offsets"].items()
        if name != "eval_policy"
    }
    envs = (
        [Grid(spec.seed * 31 + i) for i in range(C["grid_parallel_envs"])]
        if spec.task == "T2"
        else []
    )
    n = actions = queries = updates = 0
    train = evaluation = rollout = prev_elapsed = 0.0
    curve, totals = [], {}

    def observe(final=False):
        nonlocal evaluation
        t = perf_counter()
        result = evaluate(net, spec, chain, final)
        duration = perf_counter() - t
        evaluation += duration
        curve.append(
            dict(
                step=n,
                context_queries=queries,
                primitive_steps=actions,
                training_seconds=train,
                evaluation_seconds=duration,
                **result,
            )
        )

    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=False, map_location="cpu")
        if state["fingerprint"] != key:
            raise ValueError(f"{identity}: checkpoint fingerprint mismatch")
        net.load_state_dict(state["actor"])
        critic.load_state_dict(state["critic"])
        opt.load_state_dict(state["optimizer"])
        vopt.load_state_dict(state["value_optimizer"])
        for name, rng in gen.items():
            rng.set_state(state["rng"][name])
        for env, env_state in zip(envs, state["environment"]):
            env.restore(env_state)
        n, actions, queries, updates = state["steps"]
        train, evaluation, rollout, prev_elapsed = state["times"]
        curve, totals = state["curve"], state["totals"]
    else:
        observe()

    interval = max(1, spec.budget // C["eval_points"])
    time_interval = spec.time_budget / C["eval_points"]
    stopping = False

    def stop(sig, frame):
        nonlocal stopping
        stopping = True

    old_interrupt = signal.signal(signal.SIGINT, stop)
    old_terminate = signal.signal(signal.SIGTERM, stop)
    began_updates = updates
    status, failure = "INCOMPLETE", None

    def done():
        return train >= spec.time_budget if spec.time_budget else n >= spec.budget

    def save_progress():
        atomic_save(
            dict(
                fingerprint=key,
                actor=net.state_dict(),
                critic=critic.state_dict(),
                optimizer=opt.state_dict(),
                value_optimizer=vopt.state_dict(),
                rng={name: rng.get_state() for name, rng in gen.items()},
                environment=[env.state() for env in envs],
                steps=(n, actions, queries, updates),
                times=(
                    train,
                    evaluation,
                    rollout,
                    prev_elapsed + perf_counter() - start,
                ),
                curve=curve,
                totals=totals,
            ),
            checkpoint,
        )

    try:
        while not done() and not stopping:
            if stop_updates is not None and updates - began_updates >= stop_updates:
                break
            boundary = min(spec.budget, (n // interval + 1) * interval)
            remaining = (
                boundary - n
                if not spec.time_budget
                else C["rollout_decisions"] * chain.K
            )
            tick = perf_counter()
            old = copy.deepcopy(net).eval().requires_grad_(False)
            with torch.no_grad():
                batch = collect(
                    old,
                    critic,
                    spec.task,
                    spec.method,
                    chain,
                    gen,
                    envs,
                    remaining,
                    rollout_size=C["rollout_decisions"],
                )
            rollout += perf_counter() - tick
            progress = (
                n + batch[-2] - 1
                if spec.method == "fpo_adapted" and spec.protocol == "A"
                else n
            )
            rate = lr_at(spec, progress, train)
            opt.param_groups[0]["lr"] = rate
            if spec.method == "fpo_adapted" and spec.protocol == "A":
                vopt.param_groups[0]["lr"] = rate
            diag = update(
                net,
                critic,
                opt,
                vopt,
                old,
                batch,
                chain,
                spec.method,
                cfg,
                gen,
                f"{identity}:{updates}",
                key,
                proposal=proposal,
                density=density,
                settings=C,
            )
            elapsed = perf_counter() - tick
            train += elapsed
            add_diagnostics(totals, dict(diag, update_seconds=elapsed))
            n += batch[-2]
            actions += batch[-1]
            queries += len(batch[0])
            updates += 1
            crossed = (
                train
                >= (int(curve[-1]["training_seconds"] / time_interval) + 1)
                * time_interval
                if spec.time_budget
                else (n % interval == 0)
            )
            if crossed or done():
                observe(final=done())
                save_progress()
        status = "COMPLETE" if done() else "INCOMPLETE"
    except (FloatingPointError, RuntimeError, ValueError) as error:
        status, failure = "FAILED", f"{type(error).__name__}: {error}"
    finally:
        signal.signal(signal.SIGINT, old_interrupt)
        signal.signal(signal.SIGTERM, old_terminate)

    elapsed = prev_elapsed + perf_counter() - start
    if status == "INCOMPLETE":
        save_progress()
    result = dict(
        id=identity,
        fingerprint=key,
        metadata=meta,
        run=asdict(spec),
        status=status,
        failure=failure,
        curve=curve,
        interactions=n,
        primitive_steps=actions,
        context_queries=queries,
        updates=updates,
        training_seconds=train,
        evaluation_seconds=evaluation,
        rollout_seconds=rollout,
        end_to_end_seconds=elapsed,
        peak_rss_mb=rss_mb(),
        diagnostics=totals,
        optimizer_steps=int(totals.get("optimizer_steps", [0])[0]),
        time_overshoot=max(0, train - spec.time_budget) if spec.time_budget else None,
        git_commit=os.environ.get("PSR_EXPERIMENT_COMMIT")
        or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        benchmark=BENCHMARK,
    )
    json_write(durable, result)
    return result


def all_results():
    return [
        json.loads(path.read_text()) for path in sorted((OUT / "runs").glob("*.json"))
    ]
