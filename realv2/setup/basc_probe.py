"""Replay the unmodified f218930 leader and measure paired gradients before each step.

Run in the archived checkout with its cached dev checkpoints. No model writes
outside a temporary directory. The source digest enforces the original protocol.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib
import multiprocessing as mp
import numpy as np
import torch
from realv2.core import ROOT, SEEDS, read, write
from realv2.panel.common import Job, restore, seed_all
from realv2.panel import cook as c

KEY = "02cc0969427a0e1c"


def replay(task):
    seed, layout = task
    job = Job("04", "dev", seed, 0, (), KEY)
    seed_all(seed)
    kit = c.Kitchen(c.OvercookedGridworld.from_layout_name(layout))
    anchor = c.clone(job, kit.mdp, layout)
    bot = c.net(c.DIM)
    bot.load_state_dict(restore(job.folder / layout / "initial.pt"))
    expected = restore(c.cell(job, layout, c.FULL, 1.0) / "train.pt")
    step = c.leader_step
    data = []

    def measure(robot, critic, opt, human, batch, method, lag):
        cost = batch.work[:, 1].clone() * 0.5
        cost[200:] *= -1
        utility = batch.reward / 20 - lag * cost

        def gradient(lola):
            term = c.response_term(robot, human, batch, utility, lola)
            return torch.cat(
                [
                    v.flatten()
                    for v in torch.autograd.grad(term, tuple(robot.parameters()))
                ]
            )

        old, ref = gradient(False), gradient(True)
        k = len(data)
        data.append(
            dict(
                seed=seed,
                layout=layout,
                t=k,
                proxy=c.HUMANS[k % 3],
                rho=(0.2, 0.8)[(k // 3) % 2],
                hvp=old.norm().item(),
                lola=ref.norm().item(),
                cosine=torch.cosine_similarity(old, ref, dim=0).item(),
            )
        )
        step(robot, critic, opt, human, batch, method, lag)

    with TemporaryDirectory() as d, patch.object(c, "leader_step", measure):
        actual, trace = c.train(
            job, kit, bot, anchor, c.FULL, 1.0, Path(d) / "train.pt"
        )
        assert trace == expected["trace"] and len(data) == 72
        assert all(
            torch.equal(v, expected["bot"][k]) for k, v in actual.state_dict().items()
        )
    print("replayed", seed, layout, len(data), flush=True)
    return data


def main():
    old = read(ROOT / "04_BASC/results/v2/series.json")["sources"]["cook.py"]
    assert hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest() == old
    with ProcessPoolExecutor(max_workers=16, mp_context=mp.get_context("fork")) as pool:
        rows = [
            r for batch in pool.map(replay, product(SEEDS, c.LAYOUTS)) for r in batch
        ]
    ratios = np.array([r["hvp"] / r["lola"] for r in rows if r["lola"] > 1e-10])
    assert len(rows) == 1800 and np.isfinite(ratios).all() and len(ratios) > 0
    stats = dict(
        pairs=len(rows),
        defined=len(ratios),
        median=float(np.median(ratios)),
        q25=float(np.quantile(ratios, 0.25)),
        q75=float(np.quantile(ratios, 0.75)),
        cosine_median=float(
            np.median([r["cosine"] for r in rows if r["lola"] > 1e-10])
        ),
    )
    print(stats, flush=True)
    write(
        ROOT / "04_BASC/results/v2/gradient_probe.json",
        dict(
            checkout="f218930",
            source=old,
            phase="dev",
            method=c.FULL,
            budget=1.0,
            epoch=0,
            training_key=KEY,
            trace_and_actor_equal=25,
            stats=stats,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
