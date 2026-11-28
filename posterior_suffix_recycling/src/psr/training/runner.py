"""Single-GPU on-policy runner; no background jobs, replay, or suffix warm start."""

import copy
import json
import time
import signal
import traceback
import hashlib
import numpy as np
import torch
import yaml
from psr.utils import (
    ROOT,
    model_hash,
    json_write,
    append,
    sha256,
    commit,
    seed_all,
    rng_state,
    set_rng,
)
from psr.models.flow import Actor, Critic
from psr.samplers.strict import (
    Chain,
    OldDensityCache,
    candidate_log_density,
    weighted_log_ratio,
    ppo_loss,
)
from psr.algorithms import fpo, reinflow, dppo
from psr.envs.pool import Pool
from psr.evaluation.robot import generate, evaluate

METHODS = [
    "full_joint_exact",
    "terminal_only_exact",
    "psr_m4",
    "reinflow_adapted",
    "fpo_adapted",
    "dppo_adapted",
]


def build(method, device, checkpoint=None):
    actor = Actor().to(device)
    if checkpoint is not None:
        actor.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=False)["actor"]
        )
    if method == "reinflow_adapted":
        actor = reinflow.ReinFlow(actor).to(device)
    if method == "dppo_adapted":
        actor = dppo.DPPO(actor).to(device)
    return actor


def train(config, resume=False, device="cuda:0", max_wall_seconds=None):
    c = dict(config)
    task, method, seed = c["task"], c["method"], c["seed"]
    out = ROOT / "results/runs" / c["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    config_text = yaml.safe_dump(c, sort_keys=True)
    config_hash = hashlib.sha256(config_text.encode()).hexdigest()
    if (out / "config.yaml").exists() and (
        out / "config.yaml"
    ).read_text() != config_text:
        raise ValueError("Refusing config overwrite for existing run_id")
    (out / "config.yaml").write_text(config_text)
    env_record = json.loads((ROOT / "results/environment.json").read_text())
    json_write(out / "environment.json", env_record)
    status = {
        "status": "NOT_RUN",
        "primitive_env_steps": 0,
        "optimizer_steps": 0,
        "failure_reason": None,
    }
    if (
        not resume
        and (out / "status.json").exists()
        and json.loads((out / "status.json").read_text())["status"]
        in ["COMPLETE", "RUNNING", "CHECKPOINTED"]
    ):
        raise RuntimeError("Existing run: use --resume")
    engineering_smoke = c.get("stage") == "engineering_smoke"
    family = "diffusion" if method == "dppo_adapted" else "flow"
    bc_label = f"{family}_bc_smoke_2" if engineering_smoke else f"{family}_bc"
    checkpoint = ROOT / "checkpoints" / task / bc_label / "selected.pt"
    sources = json.loads((ROOT / "third_party.lock.json").read_text())
    patch = hashlib.sha256(
        b"".join(p.read_bytes() for p in sorted((ROOT / "src/psr").rglob("*.py")))
    ).hexdigest()
    manifest = {
        **c,
        "code_commit": commit(),
        "upstream_commits": {k: v["commit"] for k, v in sources.items() if k != "ccf"},
        "adapter_patch_sha256": patch,
        "config_sha256": config_hash,
        "BC_checkpoint": str(checkpoint),
        "BC_checkpoint_sha256": sha256(checkpoint) if checkpoint.exists() else None,
        "data_audit": json.loads(
            (ROOT / "results" / f"{task}_data_audit.json").read_text()
        )
        if (ROOT / "results" / f"{task}_data_audit.json").exists()
        else None,
        "split_sha256": sha256(ROOT / "results" / f"{task}_split.json")
        if (ROOT / "results" / f"{task}_split.json").exists()
        else None,
        "primitive_env_steps": 0,
        "optimizer_steps": 0,
        "train_wall_seconds": 0.0,
        "eval_wall_seconds": 0.0,
        "posterior_wall_seconds": 0.0,
        "peak_vram": None,
        "interruptions": [],
        "resumes": [],
        "failures": [],
        "actual_generation_steps": 10
        if method == "fpo_adapted"
        else 20
        if method == "dppo_adapted"
        else c["L"],
        "actual_sampler": "Gaussian initial + Euler ODE"
        if method == "fpo_adapted"
        else "DDPM denoising MDP"
        if method == "dppo_adapted"
        else "learned-noise clipped flow"
        if method == "reinflow_adapted"
        else "strict unclipped Gaussian flow",
    }
    resume_inputs = {
        "normalization_sha256": sha256(ROOT / "data" / task / "normalization.npz")
        if (ROOT / "data" / task / "normalization.npz").exists()
        else None,
        "env_metadata_sha256": sha256(ROOT / "configs" / f"{task}_env.json"),
        "data_files": manifest["data_audit"].get("files")
        if manifest["data_audit"]
        else None,
        "split_sha256": manifest["split_sha256"],
    }
    if resume and resume_inputs["data_files"]:
        dataset_dir = ROOT / "data" / task
        if any(
            not (dataset_dir / name).is_file() or sha256(dataset_dir / name) != expected
            for name, expected in resume_inputs["data_files"].items()
        ):
            raise ValueError("On-disk dataset differs from its recorded provenance")
    manifest["resume_inputs"] = resume_inputs
    for name in [
        "metrics.jsonl",
        "eval_episodes.csv",
        "diagnostics.jsonl",
        "train.log",
    ]:
        (out / name).touch(exist_ok=True)
    # CSV is initialized only on evaluation; zero byte file is not a measurement.
    if (out / "eval_episodes.csv").stat().st_size == 0:
        (out / "eval_episodes.csv").unlink()
    if device.startswith("cuda") and not torch.cuda.is_available():
        status.update(
            status="BLOCKED_COMPUTE",
            failure_reason="No accessible NVIDIA/CUDA GPU and no configured authorized remote GPU executor",
        )
        json_write(out / "manifest.json", manifest)
        json_write(out / "status.json", status)
        (out / "eval_episodes.csv").touch()
        return status
    if not checkpoint.exists():
        status.update(
            status="BLOCKED_INITIALIZATION",
            failure_reason=f"Missing common BC checkpoint: {checkpoint}",
        )
        json_write(out / "manifest.json", manifest)
        json_write(out / "status.json", status)
        return status
    bc_status = ROOT / "results" / f"{task}_{bc_label}" / "status.json"
    if not bc_status.exists() or json.loads(bc_status.read_text()).get("status") != (
        "CPU_SMOKE_BC" if engineering_smoke else "COMPLETE_BC"
    ):
        raise RuntimeError(
            "BLOCKED_INITIALIZATION: matching 100000-step BC budget not complete"
        )
    seed_all(seed)
    torch.set_num_threads(4)
    policy = build(method, device, checkpoint)
    critic = Critic().to(device)
    chain = Chain(c["L"], c["K"], c["sigma"])
    opt = torch.optim.Adam(
        [p for p in policy.parameters() if p.requires_grad], lr=c["actor_lr"]
    )
    vopt = torch.optim.Adam(critic.parameters(), lr=c["critic_lr"])
    gens = {
        k: torch.Generator(device=device).manual_seed(seed + v)
        for k, v in {
            "rollout": 10000,
            "posterior": 20000,
            "fpo": 30000,
            "minibatch": 40000,
        }.items()
    }
    manifest["parameter_counts"] = {
        "actor_total": sum(p.numel() for p in policy.parameters()),
        "actor_trainable": sum(
            p.numel() for p in policy.parameters() if p.requires_grad
        ),
        "critic": sum(p.numel() for p in critic.parameters()),
    }
    pool = None
    stop = [False]

    def request_stop(signum, frame):
        stop[0] = True

    previous = {
        sig: signal.signal(sig, request_stop) for sig in [signal.SIGINT, signal.SIGTERM]
    }
    ckpt = ROOT / "checkpoints" / c["run_id"]
    ckpt.mkdir(parents=True, exist_ok=True)
    end_to_end_base = 0.0
    n = updates = 0
    train_wall = eval_wall = posterior_wall = 0.0
    eval_index = 0
    start = time.perf_counter()

    def save():
        state = {
            "policy": policy.state_dict(),
            "critic": critic.state_dict(),
            "optimizer": opt.state_dict(),
            "critic_optimizer": vopt.state_dict(),
            "generators": {k: g.get_state() for k, g in gens.items()},
            "rng": rng_state(),
            "env": pool.state_dict(),
            "primitive_env_steps": n,
            "optimizer_steps": updates,
            "train_wall_seconds": train_wall,
            "eval_wall_seconds": eval_wall,
            "posterior_wall_seconds": posterior_wall,
            "eval_index": eval_index,
            "config_sha256": config_hash,
            "BC_checkpoint_sha256": manifest["BC_checkpoint_sha256"],
            "resume_inputs": resume_inputs,
        }
        torch.save(state, ckpt / "latest.tmp")
        (ckpt / "latest.tmp").replace(ckpt / "latest.pt")
        manifest.update(
            primitive_env_steps=n,
            optimizer_steps=updates,
            train_wall_seconds=train_wall,
            eval_wall_seconds=eval_wall,
            posterior_wall_seconds=posterior_wall,
            checkpoint=str(ckpt / "latest.pt"),
            checkpoint_sha256=sha256(ckpt / "latest.pt"),
            end_to_end_seconds=end_to_end_base + time.perf_counter() - start,
            peak_vram=torch.cuda.max_memory_allocated()
            if device.startswith("cuda")
            else None,
        )
        json_write(out / "manifest.json", manifest)

    def evaluation(initial=False, final=False):
        nonlocal eval_wall, eval_index
        count = c["initial_final_episodes"] if initial or final else c["eval_episodes"]
        base = 710000 if c["stage"] == "pilot" else 810000
        success, secs = evaluate(
            policy,
            method,
            task,
            chain,
            list(range(base, base + count)),
            out / "eval_episodes.csv",
            n,
            train_wall,
            device,
            cache_initial=initial,
        )
        eval_wall += secs
        eval_index += 1
        append(
            out / "metrics.jsonl",
            {
                "kind": "evaluation",
                "primitive_env_steps": n,
                "train_wall_seconds": train_wall,
                "eval_wall_seconds": eval_wall,
                "posterior_wall_seconds": posterior_wall,
                "success": success,
                "episodes": count,
                "initial": initial,
                "final": final,
                "end_to_end_seconds": end_to_end_base + time.perf_counter() - start,
            },
        )
        # BC anchor uses the actual algorithm deployment sampler above. Deterministic anchors separately.
        if initial and not engineering_smoke:
            for K in [1, 2, 4]:
                for det in [False, True]:
                    if K == chain.K and not det:
                        continue
                    s, secs = evaluate(
                        policy,
                        method,
                        task,
                        Chain(c["L"], K, c["sigma"]),
                        list(range(base, base + count)),
                        out / f"initial_K{K}_det{int(det)}.csv",
                        0,
                        train_wall,
                        device,
                        deterministic=det,
                        cache_initial=True,
                    )
                    eval_wall += secs
        return success

    try:
        pool = Pool(task, seed, c["n_envs"])
        if resume:
            state = torch.load(
                ckpt / "latest.pt", map_location=device, weights_only=False
            )
            if (
                state["config_sha256"] != config_hash
                or state["BC_checkpoint_sha256"] != manifest["BC_checkpoint_sha256"]
                or state.get("resume_inputs", resume_inputs) != resume_inputs
            ):
                raise ValueError("Resume provenance mismatch")
            if "resume_inputs" not in state:
                # Existing checkpoints record data/split in their original manifest.
                prior = json.loads((out / "manifest.json").read_text())
                if (
                    prior.get("data_audit") != manifest["data_audit"]
                    or prior.get("split_sha256") != manifest["split_sha256"]
                ):
                    raise ValueError("Legacy checkpoint data/split provenance mismatch")
            policy.load_state_dict(state["policy"])
            critic.load_state_dict(state["critic"])
            opt.load_state_dict(state["optimizer"])
            vopt.load_state_dict(state["critic_optimizer"])
            pool.load_state_dict(state["env"])
            for k, g in gens.items():
                g.set_state(state["generators"][k].cpu())
            set_rng(state["rng"])
            n = state["primitive_env_steps"]
            updates = state["optimizer_steps"]
            train_wall = state["train_wall_seconds"]
            eval_wall = state["eval_wall_seconds"]
            posterior_wall = state["posterior_wall_seconds"]
            eval_index = state["eval_index"]
            if (out / "manifest.json").exists():
                manifest = json.loads((out / "manifest.json").read_text())
            end_to_end_base = manifest.get("end_to_end_seconds", 0.0)
            manifest["resumes"].append(
                {"primitive_env_steps": n, "checkpoint": str(ckpt / "latest.pt")}
            )
        else:
            evaluation(initial=True)
            save()
        status["status"] = "RUNNING"
        json_write(out / "status.json", status)
        while n < c["primitive_steps"] and not stop[0]:
            if (
                max_wall_seconds is not None
                and time.perf_counter() - start >= max_wall_seconds
            ):
                stop[0] = True
                break
            t0 = time.perf_counter()
            old = copy.deepcopy(policy).eval().requires_grad_(False)
            obs_rows = []
            trace_rows = []
            raw_rows = []
            records = []
            decisions = 0
            boundary = min(
                c["primitive_steps"],
                ((n // c["eval_interval"]) + 1) * c["eval_interval"],
            )
            while decisions < c["rollout_decisions"] and n < boundary:
                obs = torch.tensor(pool.obs, device=device)
                raw, traces = generate(old, method, obs, gens["rollout"], chain)
                vals = critic(obs).detach()
                results = pool.steps(
                    raw.detach().cpu().numpy(),
                    c["K"],
                    c["gamma"],
                    min(boundary - n, (c["rollout_decisions"] - decisions) * c["K"]),
                )
                for i, r in results:
                    obs_rows.append(obs[i])
                    raw_rows.append(raw[i])
                    if traces is not None:
                        trace_rows.append(traces[i])
                    with torch.no_grad():
                        nv = critic(
                            torch.tensor(r.observation, device=device).unsqueeze(0)
                        )[0]
                    records.append(
                        (
                            i,
                            r.reward,
                            r.kappa,
                            r.terminated,
                            r.truncated,
                            vals[i].item(),
                            nv.item(),
                        )
                    )
                    n += r.kappa
                    decisions += 1
            obs = torch.stack(obs_rows)
            raw = torch.stack(raw_rows).detach()
            traces = torch.stack(trace_rows).detach() if trace_rows else None
            acc = np.zeros(c["n_envs"])
            av = np.zeros(len(records))
            returns = np.zeros(len(records))
            for i in reversed(range(len(records))):
                eid, r, k, term, trunc, v, nv = records[i]
                delta = r + c["gamma"] ** k * (not term) * nv - v
                acc[eid] = (
                    delta
                    + c["gamma"] ** k
                    * c["gae_lambda"] ** k
                    * (not term)
                    * (not trunc)
                    * acc[eid]
                )
                av[i] = acc[eid]
                returns[i] = av[i] + v
            adv = torch.tensor(av, dtype=torch.float32, device=device).detach()
            ret = torch.tensor(returns, dtype=torch.float32, device=device)
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            diag = {
                "rollout_id": f'{c["run_id"]}:{n}',
                "old_policy_sha256": model_hash(old),
                "primitive_env_steps": n,
            }
            with torch.no_grad():
                if method == "psr_m4":
                    states, pdiag = chain.posterior(
                        old, obs, traces, c["M"], gens["posterior"], c["rho"]
                    )
                    diag.update(pdiag)
                    posterior_wall += pdiag["posterior_wall_seconds"]
                elif method in [
                    "full_joint_exact",
                    "terminal_only_exact",
                    "all_step_prefix_mask",
                ]:
                    states = traces[:, None]
                elif method == "reinflow_adapted":
                    old_lp, _ = old.logprob_entropy(obs, traces)
                elif method == "dppo_adapted":
                    old_lp = old.logprobs(obs, traces)
                elif method == "fpo_adapted":
                    eps, ts, old_cfm = fpo.cache(old, obs, raw, gens["fpo"], 50)
            if method in {
                "full_joint_exact",
                "terminal_only_exact",
                "psr_m4",
                "all_step_prefix_mask",
            }:
                mode = "terminal_only_exact" if method == "psr_m4" else method
                binding = (
                    diag["rollout_id"],
                    diag["old_policy_sha256"],
                    mode,
                    config_hash,
                    chain,
                    c["M"],
                    c["rho"],
                )
                cache_start = time.perf_counter()
                old_cache = OldDensityCache.create(
                    chain, old, obs, states, mode, binding
                )
                diag["old_density_seconds"] = time.perf_counter() - cache_start
            # Posterior states are local to exactly this old snapshot and discarded after PPO updates.
            logratios = []
            losses = []
            clipfractions = []
            B = len(obs)
            repeat = 10 if method == "dppo_adapted" else 1
            for epoch in range(c["ppo_epochs"]):
                order = torch.randperm(
                    B * repeat, device=device, generator=gens["minibatch"]
                )
                for offset in range(0, len(order), c["microbatch"]):
                    flat = order[offset : offset + c["microbatch"]]
                    idx = flat // repeat
                    inds = flat % repeat
                    if len(idx) < 2:
                        continue  # upstream minibatch advantage std requires at least two observations
                    opt.zero_grad()
                    vopt.zero_grad()
                    if method in [
                        "full_joint_exact",
                        "terminal_only_exact",
                        "psr_m4",
                        "all_step_prefix_mask",
                    ]:
                        new_lp = candidate_log_density(
                            chain, policy, obs[idx], states[idx], mode
                        )
                        lr = weighted_log_ratio(new_lp - old_cache.lookup(binding, idx))
                        actor_loss = ppo_loss(lr, adv[idx], c["clip"])
                        clipvalue = c["clip"]
                    elif method == "reinflow_adapted":
                        new_lp, entropy = policy.logprob_entropy(obs[idx], traces[idx])
                        actor_loss, lr = reinflow.loss(new_lp, old_lp[idx], adv[idx])
                        actor_loss = actor_loss - 0.03 * entropy.mean()
                        clipvalue = 0.01
                    elif method == "dppo_adapted":
                        z = traces[idx]
                        mu, std = policy.mean_std(
                            z[torch.arange(len(idx), device=device), inds],
                            9 - inds,
                            obs[idx],
                        )
                        new_lp = torch.distributions.Normal(mu, std).log_prob(
                            z[torch.arange(len(idx), device=device), inds + 1]
                        )
                        actor_loss, lr = dppo.loss(
                            new_lp, old_lp[idx, inds], adv[idx], inds, c["K"]
                        )
                        clipvalue = 0.01
                    else:
                        new_cfm = fpo.loss_samples(
                            policy, obs[idx], raw[idx], eps[idx], ts[idx]
                        )
                        ratio = fpo.proxy(old_cfm[idx], new_cfm)
                        lr = ratio.log()
                        actor_loss = ppo_loss(lr, adv[idx], c["clip"])
                        clipvalue = c["clip"]
                        for group in opt.param_groups:
                            group["lr"] = max(
                                0.0,
                                c["actor_lr"] * (1 - (n - 1) / c["primitive_steps"]),
                            )
                    value_loss = 0.5 * (critic(obs[idx]) - ret[idx]).square().mean()
                    (actor_loss + c["value_coef"] * value_loss).backward()
                    if not all(
                        p.grad is None or torch.isfinite(p.grad).all()
                        for p in policy.parameters()
                    ):
                        raise FloatingPointError("Nonfinite actor gradient")
                    torch.nn.utils.clip_grad_norm_(
                        policy.parameters(), c["max_grad_norm"]
                    )
                    torch.nn.utils.clip_grad_norm_(
                        critic.parameters(), c["max_grad_norm"]
                    )
                    opt.step()
                    vopt.step()
                    updates += 1
                    logratios.extend(lr.detach().cpu().tolist())
                    losses.append(actor_loss.item())
                    clipfractions.append(
                        ((lr.exp() - 1).abs() > clipvalue).float().mean().item()
                    )
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            train_wall += time.perf_counter() - t0
            diag.update(
                log_ratio_quantiles=np.quantile(
                    logratios, [0, 0.05, 0.5, 0.95, 1]
                ).tolist()
                if logratios
                else None,
                ppo_clip_fraction=float(np.mean(clipfractions))
                if clipfractions
                else None,
                optimizer_steps=updates,
            )
            append(out / "diagnostics.jsonl", diag)
            append(
                out / "metrics.jsonl",
                {
                    "kind": "update",
                    "primitive_env_steps": n,
                    "optimizer_steps": updates,
                    "train_wall_seconds": train_wall,
                    "actor_loss": float(np.mean(losses)) if losses else None,
                },
            )
            with open(out / "train.log", "a") as f:
                f.write(
                    f"update {updates}, primitive_steps {n}, train_seconds {train_wall:.6f}\n"
                )
            if n == boundary:
                evaluation(final=n == c["primitive_steps"])
            save()
        status.update(
            status="COMPLETE" if n == c["primitive_steps"] else "CHECKPOINTED",
            primitive_env_steps=n,
            optimizer_steps=updates,
        )
        if stop[0]:
            manifest["interruptions"].append(
                {
                    "primitive_env_steps": n,
                    "reason": "signal or worker wall budget reached; safe update boundary",
                }
            )
            save()
    except BaseException as e:
        status.update(
            status="FAILED",
            primitive_env_steps=n,
            optimizer_steps=updates,
            failure_reason=repr(e),
        )
        manifest["failures"].append(
            {
                "error": repr(e),
                "traceback": traceback.format_exc(),
                "primitive_env_steps": n,
                "resume": "latest.pt is last completed update; partial update is not resumed",
            }
        )
        with open(out / "train.log", "a") as f:
            f.write(traceback.format_exc())
        json_write(out / "manifest.json", manifest)
        raise
    finally:
        json_write(out / "status.json", status)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if pool is not None:
            pool.close()
    return status
