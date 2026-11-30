"""Conditional robot configuration, BC and CUDA throughput probe."""

import argparse
from csv import DictReader
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn

from psr.algorithms import fpo
from psr.cpu_gate.learn import atomic_save
from psr.cpu_gate.common import TERMINAL
from psr.cpu_gate.posterior import guide_logpdf, physical
from psr.cpu_gate_v2.components import mean_vjp
from psr.data import Windows
from psr.envs.chunk import execute_chunk
from psr.envs.robomimic import RobotEnv
from psr.evaluation.robot import evaluate
from psr.samplers.strict import Chain, candidate_log_density
from psr.utils import ROOT, sha256
from .common import CKPT, digest
from .objectives import trust_step


PLAN = json.loads((ROOT / "configs/cpu_gate_v3/robot_pilot.json").read_text())


class TinyUNet(nn.Module):
    H = 4
    action_dim = 7
    obs_dim = 23

    def __init__(self):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 16))
        self.condition = nn.Sequential(nn.Linear(39, 64), nn.SiLU())
        self.input = nn.Conv1d(7, 32, 3, padding=1)
        self.encoder = nn.Conv1d(32, 64, 4, stride=2, padding=1)
        self.middle = nn.Sequential(
            nn.Conv1d(64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv1d(64, 64, 3, padding=1),
        )
        self.decode = nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1)
        self.output = nn.Sequential(
            nn.Conv1d(64, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv1d(32, 7, 1),
        )
        self.register_buffer(
            "frequencies", torch.exp(torch.linspace(0.0, -9.210340372, 8))
        )

    def forward(self, z, time, obs):
        times = torch.as_tensor(time, device=z.device, dtype=z.dtype).flatten()
        if times.numel() == 1:
            times = times.expand(len(z))
        phase = times[:, None] * self.frequencies[None, :]
        time_embed = self.time(torch.cat((phase.sin(), phase.cos()), 1))
        condition = self.condition(torch.cat((obs, time_embed), 1))[:, :, None]
        early = torch.nn.functional.silu(self.input(z.transpose(1, 2)))
        hidden = self.encoder(early) + condition
        decoded = self.decode(hidden + self.middle(hidden))
        return self.output(torch.cat((early, decoded), 1)).transpose(1, 2)


def provenance(task, steps):
    data = ROOT / "data" / task
    return {
        "task": task,
        "steps": steps,
        "BC": PLAN["BC"],
        "data": {
            n: sha256(data / n)
            for n in ("train.npz", "val.npz", "normalization.npz")
            if (data / n).exists()
        },
        "architecture_source": sha256(__file__),
    }


def train_bc(task, device, steps):
    started = perf_counter()
    state = provenance(task, steps)
    filename = CKPT / "robot" / f"{task}-tinyunet-flow.pt"
    model = TinyUNet().to(device)
    config = PLAN["BC"]
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    train, val = Windows(task, H=model.H), Windows(task, "validation", H=model.H)
    gen = torch.Generator(device=device).manual_seed(config["seed"])
    order = np.random.default_rng(config["seed"])
    start = perf_counter()
    for _ in range(steps):
        obs, actions = train.sample(config["batch"], order, device)
        opt.zero_grad()
        fpo.cfm(
            model,
            obs,
            actions,
            torch.randn(actions.shape, device=device, generator=gen),
            torch.rand((len(obs), 1, 1), device=device, generator=gen),
        ).mean().backward()
        opt.step()
    torch.cuda.synchronize(device)
    training_seconds = perf_counter() - start
    with torch.no_grad():
        obs, actions = val.sample(1024, np.random.default_rng(340127), device)
        loss = float(
            fpo.cfm(
                model,
                obs,
                actions,
                torch.randn(actions.shape, device=device, generator=gen),
                torch.rand((len(obs), 1, 1), device=device, generator=gen),
            ).mean()
        )
    summary = dict(
        fingerprint=digest(state),
        training_seconds=training_seconds,
        preparation_and_validation_seconds=perf_counter() - started - training_seconds,
        validation_loss=loss,
    )
    atomic_save(dict(actor=model.state_dict(), provenance=state, **summary), filename)
    return dict(
        checkpoint=str(filename), end_to_end_seconds=perf_counter() - started, **summary
    )


class ProbeDensity(nn.Module):
    def __init__(self, model, chain):
        super().__init__()
        self.model, self.chain = model, chain

    def forward(self, obs, states):
        return candidate_log_density(self.chain, self.model, obs, states, TERMINAL)


@torch.no_grad()
def robot_candidates(
    chain, old, obs, trace, calibration_obs, proposal_rng, calibration_rng
):
    """Device-aware shared rank-eight Gaussian independence MH."""
    bank, _ = chain.sample(old, calibration_obs, calibration_rng)
    anchor = chain.innovations(old, obs, trace)
    shape = anchor.shape[1:]

    def residual(vector, o, r):
        return physical(
            chain, old, o[None], r[None], vector.reshape(1, *shape), "partial"
        )[1][0]

    zero = bank.new_zeros((len(bank), shape.numel()))
    jac = torch.func.vmap(torch.func.jacrev(residual))(
        zero, calibration_obs, bank
    ).double()
    information = (jac.transpose(1, 2) @ jac).mean(0)
    values, vectors = torch.linalg.eigh(information)
    top = values[-8:].clamp_min(0)
    basis = vectors[:, -8:]
    covariance = torch.eye(
        len(information), dtype=information.dtype, device=information.device
    )
    covariance = covariance - (basis * (top / (1 + top))) @ basis.T
    lower = torch.linalg.cholesky(covariance)
    mean = mean_vjp(chain, old, obs, trace, shape, covariance)

    def score(innovation):
        path, err = physical(chain, old, obs, trace, innovation, "partial")
        vector = innovation.flatten(1).double()
        w = -0.5 * (
            vector.square().sum(1) + err.double().square().sum(1)
        ) - guide_logpdf(vector, mean, lower)
        return path, w

    _, log_w = score(anchor)
    state = trace
    states = [trace]
    for _ in range(PLAN["candidate"]["M"] - 1):
        noise = torch.randn(
            mean.shape, generator=proposal_rng, dtype=mean.dtype, device=mean.device
        )
        innovation = (mean + noise @ lower.T).reshape_as(anchor).to(anchor.dtype)
        proposal, weight = score(innovation)
        uniforms = torch.rand(
            len(obs), generator=proposal_rng, dtype=mean.dtype, device=mean.device
        )
        accept = uniforms.log() < (weight - log_w).clamp(max=0)
        state = torch.where(accept[:, None, None, None], proposal, state)
        log_w = torch.where(accept, weight, log_w)
        states.append(state)
    return torch.stack(states, 1)


def load_bc(task, device):
    path = CKPT / "robot" / f"{task}-tinyunet-flow.pt"
    saved = torch.load(path, map_location=device, weights_only=False)
    expected = provenance(task, saved["provenance"]["steps"])
    if saved["fingerprint"] != digest(expected):
        raise ValueError("Robot BC provenance changed")
    model = TinyUNet().to(device)
    model.load_state_dict(saved["actor"])
    return model


def initial(task, device):
    model = load_bc(task, device)
    cfg = PLAN["architecture"]
    chain = Chain(cfg["L"], cfg["K"], cfg["sigma"])
    pool = PLAN["evaluation_seeds"]
    seeds = list(range(pool["first"], pool["first"] + pool["initial_final_episodes"]))
    rows = []
    with TemporaryDirectory() as directory:
        for method in (TERMINAL, "fpo_adapted"):
            path = Path(directory) / f"{method}.csv"
            success, seconds = evaluate(
                model, method, task, chain, seeds, path, 0, 0.0, device=device
            )
            with path.open(newline="") as handle:
                episodes = list(DictReader(handle))
            rows.append(
                dict(
                    method=method,
                    episodes=len(episodes),
                    success=success,
                    mean_chunk_discounted_return=mean(
                        float(row["chunk_discounted_reward_sum"]) for row in episodes
                    ),
                    evaluation_seconds=seconds,
                )
            )
    return dict(task=task, evaluation_seeds=seeds, samplers=rows)


def probe(task, device, iterations):
    model = load_bc(task, device)
    cfg = PLAN["architecture"]
    chain = Chain(cfg["L"], cfg["K"], cfg["sigma"])
    gen = torch.Generator(device=device).manual_seed(910201)
    calibration_rng = torch.Generator(device=device).manual_seed(910202)
    train_windows = Windows(task, H=model.H)
    cal_order = np.random.default_rng(910203)
    env = RobotEnv(task)
    rows = []
    try:
        obs = env.reset(101001)
        for iteration in range(iterations + 2):
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            start = perf_counter()
            observations, paths, rewards = [], [], []
            steps = success = 0
            for _ in range(PLAN["budgets"]["rollout_decisions"]):
                o = torch.tensor(obs, device=device)[None]
                trace, _ = chain.sample(model, o, gen)
                chunk = execute_chunk(env, trace[0, -1].cpu().numpy(), chain.K)
                observations.append(o)
                paths.append(trace)
                rewards.append(chunk.reward)
                steps += chunk.kappa
                success += int(chunk.chunk_any_success)
                obs = (
                    env.reset()
                    if chunk.terminated or chunk.truncated
                    else chunk.observation
                )
            obs_batch, trace = torch.cat(observations), torch.cat(paths)
            calibration_obs, _ = train_windows.sample(16, cal_order, device)
            states = robot_candidates(
                chain, model, obs_batch, trace, calibration_obs, gen, calibration_rng
            )
            advantages = torch.tensor(rewards, dtype=torch.float64, device=device)
            advantages = (advantages - advantages.mean()) / (
                advantages.std(unbiased=False) + 1e-8
            )
            score = ProbeDensity(model, chain)
            names, params = zip(*score.named_parameters())

            def density(values):
                return torch.func.functional_call(
                    score, dict(zip(names, values)), (obs_batch, states)
                )

            diagnostics = trust_step(params, density, advantages, 0.02, True)
            torch.cuda.synchronize(device)
            if iteration >= 2:
                seconds = perf_counter() - start
                rows.append(
                    dict(
                        primitive_steps=steps,
                        success_chunks=success,
                        seconds=seconds,
                        primitive_steps_per_second=steps / seconds,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                        backend=PLAN["candidate"]["backend"],
                        **diagnostics,
                    )
                )
    finally:
        env.close()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["inspect", "bc", "initial", "probe"])
    p.add_argument("--task", choices=list(PLAN["tasks"]), default="can")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=PLAN["BC"]["updates"])
    p.add_argument("--iterations", type=int, default=3)
    args = p.parse_args()
    if args.command == "inspect":
        model = TinyUNet()
        x = torch.zeros(2, model.H, model.action_dim)
        out = model(x, 0.25, torch.zeros(2, model.obs_dim))
        out.square().mean().backward()
        print(
            json.dumps(
                dict(
                    parameters=sum(p.numel() for p in model.parameters()),
                    output=list(out.shape),
                    plan=PLAN,
                ),
                indent=2,
            )
        )
        return
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError(
            "Conditional robot BC, initial evaluation and probe require CUDA"
        )
    torch.manual_seed(PLAN["BC"]["seed"])
    if args.command == "bc":
        result = train_bc(args.task, args.device, args.steps)
    elif args.command == "initial":
        result = initial(args.task, args.device)
    else:
        result = probe(args.task, args.device, args.iterations)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
