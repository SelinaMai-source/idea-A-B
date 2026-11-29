"""Resumable CPU PPO experiments and two matched tiny BC initializations."""

import copy
from dataclasses import asdict
import hashlib
import json
import signal
import time
from pathlib import Path
import numpy as np
import torch
from torch.distributions import Normal
from psr.algorithms import dppo, fpo, reinflow
from psr.models.flow import Actor, Critic
from psr.evaluation.robot import generate
from psr.samplers.strict import (
    Chain,
    OldDensityCache,
    candidate_log_density,
    weighted_log_ratio,
    ppo_loss,
)
from psr.utils import model_hash, sha256, json_write
from .common import C, CKPT, OUT, FULL, TERMINAL, digest, rss_mb
from .posterior import candidates
from .tasks import demonstrations, contexts, T1_reward, Grid, task_hash, target


def actor(task):
    return Actor(
        obs_dim=4 if task == "T1" else 2,
        H=4,
        action_dim=2,
        hidden_dims=C["hidden_dims"],
    )


def atomic_save(state, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def data_hash(data):
    h = hashlib.sha256()
    for array in data:
        h.update(array.numpy().tobytes())
    return h.hexdigest()


def train_bc(output=OUT):
    data = demonstrations()
    x, a, vx, va = data
    results = {}
    for family in ["flow", "diffusion"]:
        final = CKPT / f"bc_{family}.pt"
        elapsed_start = time.perf_counter()
        if final.exists():
            result = torch.load(final, weights_only=False, map_location="cpu")
            assert result["data_sha256"] == data_hash(data)
            results[family] = {k: v for k, v in result.items() if k != "actor"}
            results[family].update(path=str(final), sha256=sha256(final))
            continue
        torch.manual_seed(41102)
        net = actor("T1")
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        schedule = dppo.DPPO(net) if family == "diffusion" else None
        order = torch.Generator().manual_seed(41103)
        noise = torch.Generator().manual_seed(41104)

        def loss(o, act, g):
            if schedule is not None:
                return schedule.bc(o, act, g)
            eps = torch.randn(act.shape, generator=g)
            t = torch.rand(len(act), 1, 1, generator=g)
            return fpo.cfm(net, o, act, eps, t).mean()

        history = []
        for step in range(1, C["bc_steps"] + 1):
            idx = torch.randint(len(x), (C["bc_batch"],), generator=order)
            value = loss(x[idx], a[idx], noise)
            opt.zero_grad()
            value.backward()
            opt.step()
            if step % 250 == 0:
                history.append({"step": step, "loss": value.item()})
        with torch.no_grad():
            validation = loss(vx, va, torch.Generator().manual_seed(41105)).item()
        result = dict(
            actor=net.state_dict(),
            validation_loss=validation,
            steps=C["bc_steps"],
            history=history,
            data_sha256=data_hash(data),
            split_sizes=[len(x), len(vx)],
            batch=C["bc_batch"],
            lr=0.001,
            wall_seconds=time.perf_counter() - elapsed_start,
            actor_parameters=sum(p.numel() for p in net.parameters()),
            structure=list(net.hidden_dims),
        )
        atomic_save(result, final)
        results[family] = {k: v for k, v in result.items() if k != "actor"}
        results[family].update(path=str(final), sha256=sha256(final))
    json_write(output / "bc.json", results)
    return results


def build(task, method, seed):
    torch.manual_seed(seed)
    net = actor(task)
    bc_path = None
    if task == "T1":
        family = "diffusion" if method == "dppo_adapted" else "flow"
        bc_path = CKPT / f"bc_{family}.pt"
        net.load_state_dict(
            torch.load(bc_path, weights_only=False, map_location="cpu")["actor"]
        )
    if method == "dppo_adapted":
        net = dppo.DPPO(net)
    if method == "reinflow_adapted":
        net = reinflow.ReinFlow(net)
    critic = Critic(4 if task == "T1" else 2, hidden_dims=C["hidden_dims"])
    return net, critic, bc_path


@torch.no_grad()
def evaluate(net, task, method, stage, chain):
    seed = 61001 if stage in ["dev", "speed", "regression"] else 97001
    g = torch.Generator().manual_seed(seed + 10000)
    if task == "T1":
        x = contexts(C["T1_eval_contexts"], torch.Generator().manual_seed(seed))
        raw, _ = generate(net, method, x, g, chain)
        rew = T1_reward(x, raw)
        return dict(reward=rew.mean().item(), eval_count=len(x))
    return evaluate_grid(net, method, seed, g, chain)


def evaluate_grid(net, method, seed, g, chain):
    # The official transition table is constructed from upstream step.
    from .tasks import grid_transitions

    positions, reward_table, done_table = grid_transitions()
    envs = [Grid(seed + i) for i in range(C["T2_eval_episodes"])]
    pos = np.stack([env.env.pos for env in envs])
    rewards = np.zeros(len(envs))
    steps = np.zeros(len(envs), int)
    success = np.zeros(len(envs), bool)
    active = np.arange(len(envs))
    while len(active):
        obs = torch.tensor(((pos[active] - 12) / 12).astype(np.float32))
        raw, _ = generate(net, method, obs, g, chain)
        moves = np.rint(np.clip(raw.numpy(), -1, 1)).astype(int) + 1
        # Active indices remain in the upstream evaluation loop's order.
        surviving = np.ones(len(active), dtype=bool)
        for j in range(2):
            ix = active[surviving]
            move = moves[surviving, j]
            x, y = pos[ix].T
            mvx, mvy = move.T
            r = reward_table[x, y, mvx, mvy]
            reached = done_table[x, y, mvx, mvy]
            pos[ix] = positions[x, y, mvx, mvy]
            rewards[ix] += C["gamma"] ** steps[ix] * r
            steps[ix] += 1
            success[ix] |= reached
            surviving[surviving] = ~(reached | (steps[ix] >= 100))
        active = active[surviving]
    return dict(
        discounted_return=float(rewards.mean()),
        success=float(success.mean()),
        goal_steps=float(steps[success].mean()) if success.any() else None,
        eval_count=len(envs),
    )


def initial_metrics(net, task, method, stage, chain, cache=True):
    # Count full state, sampler, preprocessing, metadata and exact eval seed scheme.
    sampler = method if method.endswith("_adapted") else "strict_gaussian"
    key = digest(
        dict(
            policy=model_hash(net),
            sampler=sampler,
            chain=asdict(chain),
            task=task_hash(task),
            eval_seed=61001 if stage in ["dev", "speed", "regression"] else 97001,
            eval_count=C["T1_eval_contexts"] if task == "T1" else C["T2_eval_episodes"],
            eval_code=sha256(__file__),
        )
    )
    p = CKPT / "eval_cache" / f"{key}.json"
    if cache and p.exists():
        saved = json.loads(p.read_text())
        return saved["metrics"], saved["seconds"], True, key
    start = time.perf_counter()
    row = evaluate(net, task, method, stage, chain)
    took = time.perf_counter() - start
    if cache:
        json_write(p, dict(metrics=row, seconds=took))
    return row, took, False, key


def collect(old, critic, task, method, chain, gen, envs, remaining, rollout_size=None):
    size = min(remaining, rollout_size or C["rollout_decisions"])
    if task == "T1":
        obs = contexts(size, gen["environment"])
        raw, path = generate(old, method, obs, gen["rollout"], chain)
        ret = (
            -(raw[:, : chain.K].clamp(-1, 1) - target(obs)[:, None])
            .square()
            .mean((1, 2))
        )
        return obs, raw, path, ret - critic(obs), ret, size, chain.K * size
    rows = []
    queries, n = 0, 0
    while queries < size and n < remaining:
        active = min(
            len(envs), size - queries, (remaining - n + chain.K - 1) // chain.K
        )
        obs = torch.tensor(np.stack([env.obs for env in envs[:active]]))
        raw, path = generate(old, method, obs, gen["rollout"], chain)
        obs_values = critic(obs)
        results = []
        for i in range(active):
            r = envs[i].chunk(raw[i].numpy(), remaining - n, K=chain.K)
            n += r.kappa
            queries += 1
            results.append(r)
        next_values = critic(torch.tensor(np.stack([r.observation for r in results])))
        for i, r in enumerate(results):
            rows.append(
                (
                    i,
                    obs[i],
                    raw[i],
                    path[i] if path is not None else None,
                    r,
                    obs_values[i].item(),
                    next_values[i].item(),
                )
            )
    acc = np.zeros(len(envs))
    adv = []
    ret = []
    for i, _, _, _, r, v, nv in reversed(rows):
        discount = C["gamma"] ** r.kappa
        delta = r.reward + discount * nv * (not r.terminated) - v
        acc[i] = delta + discount * C["lambda"] ** r.kappa * acc[i] * (
            not (r.terminated or r.truncated)
        )
        adv.append(acc[i])
        ret.append(acc[i] + v)
    return (
        torch.stack([r[1] for r in rows]),
        torch.stack([r[2] for r in rows]),
        torch.stack([r[3] for r in rows]) if rows[0][3] is not None else None,
        torch.tensor(adv[::-1], dtype=torch.float32),
        torch.tensor(ret[::-1], dtype=torch.float32),
        n,
        n,
    )


def score_weighted(chain, policy, obs, states, mode, weights, old_lp=None):
    # Avoid any backward or density work on rejected hard-fork proposals.
    expanded = obs.repeat_interleave(states.size(1), 0)
    mask = weights.flatten() > 0
    path = states.flatten(0, 1)[mask]
    values = chain.log_density(policy, expanded[mask], path, mode)
    if old_lp is None:
        return (
            torch.zeros_like(weights)
            .flatten()
            .masked_scatter(mask, values)
            .reshape_as(weights)
        )
    ell = values - old_lp.flatten()[mask]
    logs = (
        torch.full_like(weights, -torch.inf)
        .flatten()
        .masked_scatter(mask, ell)
        .reshape_as(weights)
    )
    return weighted_log_ratio(logs, weights)


def update(
    net,
    critic,
    opt,
    vopt,
    old,
    batch,
    chain,
    method,
    kernel,
    gen,
    rollout_id,
    config_hash,
    *,
    proposal=None,
    density=None,
    settings=None,
):
    settings = C if settings is None else settings
    scorer = chain if density is None else density
    obs, raw, trace, adv, ret, _, _ = batch
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    mode = FULL if method == FULL else TERMINAL
    binding = (rollout_id, model_hash(old), mode, config_hash, chain, kernel)
    diagnostics = dict(old_policy_sha256=binding[1], rollout_id=rollout_id)
    posterior = guide = 0.0
    density_start = time.perf_counter()
    with torch.no_grad():
        if method == "fpo_adapted":
            eps, t, old_cfm = fpo.cache(
                old, obs, raw, gen["posterior"], N=settings.get("fpo_samples", 50)
            )
        elif method == "dppo_adapted":
            old_lp = old.logprobs(obs, trace)
        elif method == "reinflow_adapted":
            old_lp, _ = old.logprob_entropy(obs, trace)
        else:
            states, weights = (
                trace[:, None],
                torch.ones(len(obs), 1, dtype=torch.float64),
            )
            if proposal is not None:
                states, weights, diagnostics_p = proposal(
                    chain, old, obs, trace, kernel, gen
                )
                diagnostics.update(diagnostics_p)
            elif kernel:
                states, weights, diagnostics_p = candidates(
                    chain, old, obs, trace, kernel, gen["posterior"]
                )
                diagnostics.update(diagnostics_p)
            posterior = diagnostics.get("posterior_seconds", 0.0)
            guide = diagnostics.get("guide_seconds", 0.0)
            diagnostics["effective_M"] = states.shape[1]
            if getattr(kernel, "fork", "") == "hard":
                old_cache = OldDensityCache(
                    binding, score_weighted(chain, old, obs, states, mode, weights)
                )
            else:
                old_cache = OldDensityCache.create(
                    scorer, old, obs, states, mode, binding
                )
    density_seconds = max(0.0, time.perf_counter() - density_start - posterior)
    old_density_seconds = density_seconds
    backward_seconds = 0.0
    max_ratio_shift = 0.0
    steps = 0
    for epoch in range(settings["epochs"]):
        repeats = net.ft if method == "dppo_adapted" else 1
        order = torch.randperm(len(obs) * repeats, generator=gen["optimization"])
        for flat in order.split(settings["minibatch"] * repeats):
            idx, inds = flat // repeats, flat % repeats
            if len(idx) < 2:
                continue
            opt.zero_grad()
            vopt.zero_grad()
            start = time.perf_counter()
            if method == "fpo_adapted":
                lr = fpo.proxy(
                    old_cfm[idx],
                    fpo.loss_samples(
                        net,
                        obs[idx],
                        raw[idx],
                        eps[idx],
                        t[idx],
                        microbatch=settings.get("fpo_microbatch", 1024),
                    ),
                ).log()
                loss = ppo_loss(lr, adv[idx], settings["clip"])
            elif method == "dppo_adapted":
                mu, std = net.mean_std(trace[idx, inds], net.ft - 1 - inds, obs[idx])
                loss, lr = dppo.loss(
                    Normal(mu, std).log_prob(trace[idx, inds + 1]),
                    old_lp[idx, inds],
                    adv[idx],
                    inds,
                    K=chain.K,
                    ft=net.ft,
                )
            elif method == "reinflow_adapted":
                lp, entropy = net.logprob_entropy(obs[idx], trace[idx])
                loss, lr = reinflow.loss(lp, old_lp[idx], adv[idx])
                loss = loss - 0.03 * entropy.mean()
            else:
                den = old_cache.lookup(binding, idx)
                if getattr(kernel, "fork", "") == "hard":
                    lr = score_weighted(
                        chain, net, obs[idx], states[idx], mode, weights[idx], den
                    )
                else:
                    ell = (
                        candidate_log_density(scorer, net, obs[idx], states[idx], mode)
                        - den
                    )
                    lr = weighted_log_ratio(ell, weights[idx])
                loss = ppo_loss(lr, adv[idx], settings["clip"])
            value = (critic(obs[idx]) - ret[idx]).square().mean()
            density_seconds += time.perf_counter() - start
            start = time.perf_counter()
            (loss + 0.5 * value).backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            torch.nn.utils.clip_grad_norm_(
                critic.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            vopt.step()
            backward_seconds += time.perf_counter() - start
            if steps:
                max_ratio_shift = max(max_ratio_shift, float(lr.detach().abs().max()))
            steps += 1
    return dict(
        diagnostics,
        guide_seconds=guide,
        posterior_seconds=posterior,
        old_density_seconds=old_density_seconds,
        density_seconds=density_seconds,
        backward_seconds=backward_seconds,
        optimizer_steps=steps,
        later_minibatch_max_abs_log_ratio=max_ratio_shift,
    )


def run(
    task,
    method,
    kernel,
    lr,
    seed,
    stage,
    budget,
    *,
    stop_updates=None,
    tag="",
    deadline=None,
):
    run_id = f"{stage}-{task}-{method}-{lr:g}-{seed}{tag}"
    save = CKPT / f"{run_id}.pt"
    durable = OUT / "runs" / f"{run_id}.json"
    start_wall = time.perf_counter()
    net, critic, bc = build(task, method, seed)
    config = dict(
        task=task,
        method=method,
        kernel=asdict(kernel) if kernel else None,
        lr=lr,
        seed=seed,
        stage=stage,
        budget=budget,
        protocol=C,
        task_sha256=task_hash(task),
        model_structure=[list(actor(task).hidden_dims), C["hidden_dims"]],
        initial_policy_sha256=model_hash(net),
        initial_critic_sha256=model_hash(critic),
        BC_sha256=sha256(bc) if bc else None,
        BC_path=str(bc) if bc else None,
        runner_code_sha256=digest(
            {
                name: sha256(Path(__file__).with_name(name))
                for name in ["learn.py", "tasks.py", "posterior.py"]
            }
        ),
    )
    key = digest(config)
    if durable.exists():
        done = json.loads(durable.read_text())
        if done["status"] == "COMPLETE":
            if done["config_hash"] != key:
                raise ValueError(f"{run_id}: completed provenance differs")
            return done
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    vopt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    gen = {
        name: torch.Generator().manual_seed(seed + offset)
        for name, offset in [
            ("environment", 1),
            ("rollout", 2),
            ("optimization", 3),
            ("posterior", 4),
        ]
    }
    envs = [Grid(seed * 31 + i) for i in range(16)] if task == "T2" else []
    chain = Chain()
    n = actions = 0
    train_wall = eval_wall = 0.0
    curve = []
    diagnostics = []
    if save.exists():
        state = torch.load(save, weights_only=False, map_location="cpu")
        if state["config_hash"] != key:
            raise ValueError(f"{run_id}: resume provenance differs")
        net.load_state_dict(state["actor"])
        critic.load_state_dict(state["critic"])
        opt.load_state_dict(state["adam"])
        vopt.load_state_dict(state["critic_adam"])
        for name, item in gen.items():
            item.set_state(state["rng"][name])
        for env, s in zip(envs, state["env"]):
            env.restore(s)
        n, actions = state["steps"], state["actions"]
        train_wall, eval_wall = state["train_seconds"], state["eval_seconds"]
        curve, diagnostics = state["curve"], state["diagnostics"]
    else:
        metrics, secs, hit, cache_key = initial_metrics(
            net, task, method, stage, chain, cache=stage not in ["speed", "regression"]
        )
        eval_wall += secs
        curve.append(
            dict(
                step=0,
                actions=0,
                training_seconds=0.0,
                eval_seconds=secs,
                eval_cache_hit=hit,
                eval_cache_key=cache_key,
                **metrics,
            )
        )
    should_stop = False

    def stop(sig, frame):
        nonlocal should_stop
        should_stop = True

    previous = signal.signal(signal.SIGINT, stop)
    previous_term = signal.signal(signal.SIGTERM, stop)
    eval_interval = max(
        1, budget // (2 if stage in ["speed", "regression"] else C["eval_points"])
    )
    new_updates = 0
    try:
        while n < budget and not should_stop:
            if deadline is not None and time.time() >= deadline:
                break
            begin = time.perf_counter()
            boundary = min(budget, (n // eval_interval + 1) * eval_interval)
            old = copy.deepcopy(net).eval().requires_grad_(False)
            with torch.no_grad():
                batch = collect(
                    old, critic, task, method, chain, gen, envs, boundary - n
                )
            if method == "fpo_adapted":
                opt.param_groups[0]["lr"] = lr * (1 - n / budget)
            diag = update(
                net,
                critic,
                opt,
                vopt,
                old,
                batch,
                chain,
                method,
                kernel,
                gen,
                f"{run_id}:{len(diagnostics)}",
                key,
            )
            n += batch[-2]
            actions += batch[-1]
            train_wall += time.perf_counter() - begin
            diagnostics.append(dict(step=n, **diag))
            new_updates += 1
            if n == boundary:
                begin = time.perf_counter()
                metrics = evaluate(net, task, method, stage, chain)
                eval_wall += time.perf_counter() - begin
                curve.append(
                    dict(
                        step=n,
                        actions=actions,
                        training_seconds=train_wall,
                        eval_seconds=eval_wall,
                        **metrics,
                    )
                )
            state = dict(
                config_hash=key,
                actor=net.state_dict(),
                critic=critic.state_dict(),
                adam=opt.state_dict(),
                critic_adam=vopt.state_dict(),
                rng={k: g.get_state() for k, g in gen.items()},
                env=[env.state() for env in envs],
                steps=n,
                actions=actions,
                curve=curve,
                diagnostics=diagnostics,
                train_seconds=train_wall,
                eval_seconds=eval_wall,
            )
            atomic_save(state, save)
            if stop_updates is not None and new_updates >= stop_updates:
                break
    finally:
        signal.signal(signal.SIGINT, previous)
        signal.signal(signal.SIGTERM, previous_term)
    metric = "reward" if task == "T1" else "discounted_return"
    auc = (
        float(np.trapz([r[metric] for r in curve], [r["step"] for r in curve]) / budget)
        if n == budget
        else None
    )
    row = dict(
        run_id=run_id,
        status="COMPLETE" if n == budget else "PAUSED_AT_UPDATE",
        steps=n,
        actions=actions,
        config_hash=key,
        task=task,
        method=method,
        stage=stage,
        seed=seed,
        lr=lr,
        budget=budget,
        checkpoint=str(save),
        checkpoint_sha256=sha256(save) if save.exists() else None,
        config=config,
        curve=curve,
        diagnostics=diagnostics,
        AUC=(-auc if task == "T1" else auc) if auc is not None else None,
        initialization=curve[0][metric],
        final=curve[-1][metric] if n == budget else None,
        improvement=curve[-1][metric] - curve[0][metric] if n == budget else None,
        train_seconds=train_wall,
        eval_seconds=eval_wall,
        measured_eval_seconds=eval_wall
        - (curve[0]["eval_seconds"] if curve[0].get("eval_cache_hit") else 0),
        invocation_seconds=time.perf_counter() - start_wall,
        peak_rss_mb=rss_mb(),
        actor_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        critic_parameters=sum(p.numel() for p in critic.parameters()),
        adaptation="official-code-adapted small-task comparison"
        if method.endswith("_adapted")
        else "strict Gaussian policy",
    )
    json_write(durable, row)
    return row
