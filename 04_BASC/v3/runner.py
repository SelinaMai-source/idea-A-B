"""Paired panel. A restart reuses each completed training block and deployment."""

import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os, sys
import numpy as np
from realv2.core import LAB, ROOT, SEEDS, digest, read, write
from realv2.panel.common import Job, save, restore, seed_all
from realv2.panel import cook as c
from .data import verify, KEY
from .world import play
from .leader import Leader, PPO
from .public import BB, WB, STATIC, GRID, BASELINES, VARIANTS

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results"
PANEL = LAB / "panel"
ALL = BASELINES + VARIANTS


def fingerprint(name):
    files = [HERE / f"{n}.py" for n in ("data", "world", "leader", "public", "runner")]
    files.extend(
        ROOT / "realv2/panel" / f"{n}.py" for n in ("common", "cook", "kitchen")
    )
    if name in VARIANTS:
        files.append(HERE / "method.py")
    return digest("".join(p.read_text() for p in files))


def paths(seed, layout, name, revision=0):
    run = (
        PANEL
        / fingerprint(name)[:16]
        / str(seed)
        / layout
        / f"m{ALL.index(name)}-r{revision}"
    )
    return run / "state.pt", run


class Population:
    def __init__(self, job, kit, base, name):
        self.name = name
        self.base = base
        self.kit = kit
        self.pool = (
            c.population(job, kit, base, "MEP" if name == "MEP" else "FCP")
            if name in STATIC
            else []
        )
        if name == "COLE":
            self.pool = self.pool[2::3]
        self.initial = len(self.pool)
        self.payoff = np.zeros(self.initial)

    def choose(self, step, actor, seed):
        if self.name == "COLE":
            # The static COLE actor always receives zero history. Project it
            # exactly to the public board space before adding to the population.
            peer = copy.deepcopy(self.base)
            weights = actor.state_dict()
            weights["0.weight"] = weights["0.weight"][:, : c.DIM].contiguous()
            peer.load_state_dict(weights)
            actor = peer
        if self.name == "COLE" and step % 5 == 0:
            if step:
                self.pool.append(copy.deepcopy(actor))
            n = len(self.pool)
            payoff = np.zeros((n, n))
            for i in range(n):
                for j in range(i):
                    payoff[i, j] = payoff[j, i] = c.episode(
                        self.kit,
                        self.pool[i],
                        self.pool[j],
                        seed + i * 100 + j,
                        capture=False,
                    )[0]["reward"]
            np.fill_diagonal(payoff, -np.inf)
            self.payoff = np.bincount(payoff.argmax(1), minlength=n).astype(float)
        w = 1 / (1 + self.payoff)
        self.index = np.random.default_rng(seed).choice(len(w), p=w / w.sum())
        return actor if self.name == "COLE" and step % 4 == 0 else self.pool[self.index]

    def snapshot(self):
        return self.payoff.tolist(), [m.state_dict() for m in self.pool[self.initial :]]

    def load(self, state):
        payoff, peers = state
        self.payoff = np.asarray(payoff)
        for weights in peers:
            model = copy.deepcopy(self.base)
            model.load_state_dict(weights)
            self.pool.append(model)


def task(args):
    seed, layout, name, rev, phase = args
    if phase not in ("dev", "test"):
        raise ValueError(phase)
    if phase == "test":
        from .gate import verify_weight

        verify_weight(seed, layout, name, rev)
    ck, folder = paths(seed, layout, name, rev)
    result = folder / f"{phase}.json"
    if result.exists():
        return "cached"
    job = Job("04", "dev", seed, 0, (), KEY)
    stream = Job("04", phase, seed, 0, (), KEY)
    seed_all(seed)
    mdp = c.OvercookedGridworld.from_layout_name(layout)
    kit = c.Kitchen(mdp)
    anchor = c.clone(job, mdp, layout)
    base = c.net(c.DIM)
    base.load_state_dict(restore(job.base / KEY / f"actor-{seed}-{layout}.pt"))
    seed_all(job.rng(layout + "/leader"))
    if name in VARIANTS:
        from .method import Commitment

        model = Commitment(base, name, rev)
    else:
        model = Leader(base, name)
    trainer = PPO(model)
    pool = Population(job, kit, base, name)
    trace = []
    if ck.exists():
        state = restore(ck)
        trainer.load(state["model"])
        pool.load(state["pool"])
        trace = state["trace"]
    if phase == "test" and len(trace) != len(GRID):
        raise RuntimeError("Frozen policy missing")
    schedule = np.random.default_rng(job.rng(layout + "/schedule")).permutation(
        len(GRID)
    )
    for step in range(len(trace), len(GRID)):
        kind, cost, seat = GRID[schedule[step]]
        rng = job.rng(f"{layout}/train/{step}")
        if name in STATIC:
            partner = pool.choose(step, model.actor, rng)
            kind, cost = None, 0.0
        else:
            partner = anchor
        rows, batch, oracle = play(
            kit,
            model,
            partner,
            rng,
            kind,
            cost,
            seat,
            c.shaping(step, len(GRID)),
            surrogate=name == BB,
            oracle=name == WB,
        )
        score = sum(r["reward"] for r in rows)
        if name == "MEP":
            pool.payoff[pool.index] = 0.8 * pool.payoff[pool.index] + 0.2 * score / 5
        diag = trainer.update(batch, oracle)
        trace.append(
            dict(
                block=step + 1, reward=score, shaping=c.shaping(step, len(GRID)), **diag
            )
        )
        save(ck, dict(trace=trace, model=trainer.checkpoint(), pool=pool.snapshot()))
    partial = folder / f"{phase}.progress.json"
    data = read(partial) if partial.exists() else []
    for kind, cost, seat in GRID[len(data) :]:
        # Common random numbers over leaders AND costs. No evaluation-time oracle.
        rng = stream.rng(f"{layout}/eval/{kind}/{seat}")
        rows, _, _ = play(kit, model, anchor, rng, kind, cost, seat)
        data.append(dict(learner=kind, cost=cost, seat=seat, rng=rng, rows=rows))
        write(partial, data)
    write(
        result,
        dict(
            seed=seed,
            layout=layout,
            method=name,
            rev=rev,
            split=phase,
            source=fingerprint(name),
            data=data,
            trace=trace,
        ),
    )
    partial.unlink(missing_ok=True)
    return "done"


def run(names, revision=0, phase="dev"):
    verify()
    if phase == "test":
        from .gate import authorize

        authorize(revision)
    elif any(n in VARIANTS for n in names):
        from .gate import require_stage1

        require_stage1()
    jobs = [
        (s, l, n, revision if n in VARIANTS else 0, phase)
        for s in SEEDS
        for l in c.LAYOUTS
        for n in names
    ]
    print("start", phase, revision, len(jobs), fingerprint(names[0]), flush=True)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 12))) as pool:
        futures = {pool.submit(task, j): j for j in jobs}
        for i, f in enumerate(as_completed(futures)):
            print(i + 1, len(jobs), f.result(), futures[f], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "stage1":
        run(BASELINES)
    elif sys.argv[1] == "stage2":
        run(VARIANTS, int(sys.argv[2]))
    elif sys.argv[1] == "test":
        run(ALL, int(sys.argv[2]), "test")
    else:
        raise ValueError("unknown phase")
