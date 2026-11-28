import copy
import time
import signal
import json
import hashlib
import yaml
from pathlib import Path
import numpy as np
import torch
from psr.models.flow import Actor
from psr.algorithms.dppo import DPPO
from psr.algorithms.fpo import cfm
from psr.data import Windows, audit
from psr.utils import (
    ROOT,
    json_write,
    append,
    seed_all,
    rng_state,
    set_rng,
    sha256,
    commit,
)


def train_bc(
    task, family, steps=100000, device="cuda:0", resume=False, max_wall_seconds=None
):
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "BLOCKED_COMPUTE: CUDA GPU is required for budgeted BC; use --device cpu only for explicitly labeled smoke"
        )
    seed_all(42)
    torch.set_num_threads(4)
    rng = np.random.default_rng(42)
    train = Windows(task)
    val = Windows(task, "validation")
    data = audit(task)
    actor = Actor().to(device)
    ema = copy.deepcopy(actor).requires_grad_(False)
    diffusion = DPPO(actor).to(device) if family == "diffusion" else None
    opt = torch.optim.Adam(actor.parameters(), lr=1e-4, weight_decay=1e-6)
    g = torch.Generator(device=device).manual_seed(42)
    label = f"{family}_bc" if steps == 100000 else f"{family}_bc_smoke_{steps}"
    out = ROOT / "checkpoints" / task / label
    out.mkdir(parents=True, exist_ok=True)
    log = ROOT / "results" / f"{task}_{label}"
    log.mkdir(parents=True, exist_ok=True)
    config = {
        "task": task,
        "family": family,
        "seed": 42,
        "target_steps": steps,
        "batch_size": 256,
        "learning_rate": 1e-4,
        "weight_decay": 1e-6,
        "ema": 0.995,
        "validation_interval": 1000,
        "validation_windows": 1024,
        "device": device,
        "initialization": "random BC actor, no RL",
    }
    config_text = yaml.safe_dump(config, sort_keys=True)
    (log / "config.yaml").write_text(config_text)
    previous_status = (
        json.loads((log / "status.json").read_text())
        if (log / "status.json").exists()
        else None
    )
    if (ROOT / "results/environment.json").exists():
        (log / "environment.json").write_text(
            (ROOT / "results/environment.json").read_text()
        )
    for name in ["eval_episodes.csv", "diagnostics.jsonl", "train.log"]:
        (log / name).touch(exist_ok=True)
    step = 0
    best = float("inf")
    elapsed = 0.0
    if resume:
        c = torch.load(out / "latest.pt", map_location=device, weights_only=False)
        actor.load_state_dict(c["actor"])
        ema.load_state_dict(c["ema"])
        opt.load_state_dict(c["optimizer"])
        step = c["step"]
        best = c["best"]
        rng.bit_generator.state = c["numpy_rng"]
        g.set_state(c["generator"].cpu())
        set_rng(c["rng"])
        elapsed = c["elapsed"]
    start = time.perf_counter()
    stop = [False]

    def request_stop(sig, frame):
        stop[0] = True

    previous = {
        sig: signal.signal(sig, request_stop) for sig in [signal.SIGINT, signal.SIGTERM]
    }

    def objective(net, o, a, gen):
        if family == "diffusion":
            t = torch.randint(20, (len(o),), device=device, generator=gen)
            eps = torch.randn(a.shape, device=device, generator=gen)
            ac = diffusion.ac[t, None, None]
            return (
                (net(ac.sqrt() * a + (1 - ac).sqrt() * eps, t, o) - eps).square().mean()
            )
        eps = torch.randn(a.shape, device=device, generator=gen)
        t = torch.rand((len(o), 1, 1), device=device, generator=gen)
        return cfm(net, o, a, eps, t).mean()

    for step in range(step + 1, steps + 1):
        o, a = train.sample(256, rng, device)
        loss = objective(actor, o, a, g)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for e, p in zip(ema.parameters(), actor.parameters()):
                e.mul_(0.995).add_(p, alpha=0.005)
        if (
            max_wall_seconds is not None
            and time.perf_counter() - start >= max_wall_seconds
        ):
            stop[0] = True
        if step % 1000 == 0 or step == steps or stop[0]:
            vg = torch.Generator(device=device).manual_seed(20261128)
            vr = np.random.default_rng(20261128)
            with torch.no_grad():
                vl = (
                    sum(
                        objective(ema, *val.sample(256, vr, device), vg).item()
                        for _ in range(4)
                    )
                    / 4
                )
            row = {
                "optimizer_steps": step,
                "window_exposures": step * 256,
                "train_loss": loss.item(),
                "validation_loss": vl,
                "train_wall_seconds": elapsed + time.perf_counter() - start,
            }
            append(log / "metrics.jsonl", row)
            with (log / "train.log").open("a") as f:
                f.write(json.dumps(row) + "\n")
            if vl < best:
                best = vl
                torch.save(
                    {
                        "actor": ema.state_dict(),
                        "step": step,
                        "validation_loss": vl,
                        "family": family,
                        "task": task,
                    },
                    out / "selected.pt",
                )
            state = {
                "actor": actor.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": opt.state_dict(),
                "step": step,
                "best": best,
                "numpy_rng": rng.bit_generator.state,
                "generator": g.get_state(),
                "rng": rng_state(),
                "elapsed": elapsed + time.perf_counter() - start,
            }
            torch.save(state, out / "latest.tmp")
            (out / "latest.tmp").replace(out / "latest.pt")
            print(task, family, row, flush=True)
            if stop[0]:
                break
    json_write(
        log / "status.json",
        {
            "status": "COMPLETE_BC"
            if step == 100000
            else "CHECKPOINTED_BC"
            if steps == 100000
            else "CPU_SMOKE_BC",
            "steps": step,
            "target_steps": steps,
            "seed": 42,
            "checkpoint": str(out / "selected.pt"),
            "checkpoint_sha256": sha256(out / "selected.pt"),
            "best_validation_loss": best,
            "code_commit": commit(),
            "data": data["files"],
            "wall_seconds": elapsed + time.perf_counter() - start,
        },
    )
    for sig, handler in previous.items():
        signal.signal(sig, handler)
    json_write(
        log / "manifest.json",
        {
            "run_id": f"{task}_{label}",
            "method": f"{family}_BC",
            "task": task,
            "code_commit": commit(),
            "bc_source_sha256": sha256(Path(__file__)),
            "config_sha256": hashlib.sha256(config_text.encode()).hexdigest(),
            "seed": 42,
            "optimizer_steps": step,
            "primitive_env_steps": 0,
            "window_exposures": step * 256,
            "H": 4,
            "cond_steps": 1,
            "data_files": data["files"],
            "split_sha256": sha256(ROOT / "results" / f"{task}_split.json"),
            "normalization_origin": data["normalization_origin"],
            "checkpoint": str(out / "selected.pt"),
            "checkpoint_sha256": sha256(out / "selected.pt"),
            "train_wall_seconds": elapsed + time.perf_counter() - start,
            "resumed": resume,
            "previous_status": previous_status,
            "evaluation_status": "NOT_RUN: this entry is BC optimization, not initial robot evaluation",
            "actor_parameters": sum(p.numel() for p in actor.parameters()),
        },
    )
    return out / "selected.pt"
