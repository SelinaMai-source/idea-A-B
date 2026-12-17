"""Post hoc, dev-only calibration audit of a frozen full policy.

The simulator replays the original chain. Cost labels are joined to predictions
only after inference. The replay must reproduce all five recorded games.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import pandas as pd
import torch

from realv2.core import SEEDS, read, write
from realv2.panel import cook as c
from realv2.panel.common import Job, restore, seed_all

from .method import Commitment
from .public import FULL
from .runner import KEY, OUT, paths
from .world import play


@torch.no_grad()
def infer(policy, b):
    z, pred = policy.replay(b.summaries)
    p = torch.stack(pred)
    logits = policy.actor(torch.cat((b.state, z), 1)).softmax(1)
    blank = policy.actor(torch.cat((b.state, torch.zeros_like(z)), 1)).softmax(1)
    # A fixed-state sensitivity test, not a counterfactual deployment score.
    return dict(
        estimate=p[:, 2].mean().item(),
        end_estimate=p[-1, 2].item(),
        share_estimate=p[:, 0].mean().item(),
        tv=(logits - blank).abs().sum(1).mean().item() / 2,
        changed=(logits.argmax(1) != blank.argmax(1)).float().mean().item(),
    )


def audit(key):
    seed, layout, rev = key
    seed_all(seed)
    ck, folder = paths(seed, layout, FULL, rev)
    path = folder / "dev_audit.json"
    output = read(path) if path.exists() else []
    records = read(folder / "dev.json")["data"]
    kit = c.Kitchen(c.OvercookedGridworld.from_layout_name(layout))
    anchor = c.clone(Job("04", "dev", seed, 0, (), KEY), kit.mdp, layout)
    model = Commitment(c.net(c.DIM), FULL, rev)
    model.load_state_dict(restore(ck)["model"]["policy"])
    model.eval()
    for cell in records[len(output) :]:
        rows, b, _ = play(
            kit, model, anchor, cell["rng"], cell["learner"], cell["cost"], cell["seat"]
        )
        assert rows == cell["rows"]
        result = infer(model, b)
        output.append(
            dict(
                seed=seed,
                layout=layout,
                revision=rev,
                learner=cell["learner"],
                cost=cell["cost"],
                seat=cell["seat"],
                **result,
            )
        )
        write(path, output)
    return output


if __name__ == "__main__":
    r = int(sys.argv[1])
    assert (OUT / f"dev_r{r}_decision_v3.json").exists()
    with ProcessPoolExecutor(int(os.getenv("PROBE_WORKERS", 2))) as pool:
        data = []
        for j, rows in enumerate(pool.map(audit, product(SEEDS, c.LAYOUTS, [r]))):
            print("verified", j + 1, flush=True)
            data.extend(rows)
    df = pd.DataFrame(data)
    assert len(df) == 600
    df.to_csv(OUT / f"dev_r{r}_probe_v3.csv", index=False)
    print(
        df.groupby("cost")[["estimate", "end_estimate", "tv", "changed"]]
        .mean()
        .to_string()
    )
