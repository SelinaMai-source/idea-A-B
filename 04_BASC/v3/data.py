"""Preparation uses only the upstream training split."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from realv2.core import LAB, SEEDS
from realv2.panel import cook as c, kitchen
from realv2.panel.common import Job, save, seed_all

PIN = "739950a079cdaed5a44fcc662efc40244c205d06"
BLOBS = {
    "human_aware_rl/static/human_data/cleaned/2019_hh_trials_train.pickle": "8c13713d57217ac357e03ba555ba5e281457ac60",
    "human_aware_rl/static/human_data/cleaned/2020_hh_trials_train.pickle": "ea277ed24371c49e0abf11a2a6539d94b8bd9c23",
    "overcooked_ai_py/mdp/overcooked_env.py": "862fcbc1c71dda0f90f5be762e7ebda031cc88fd",
    "overcooked_ai_py/mdp/overcooked_mdp.py": "8c7a08549a5cc9fa60e2500577072eb248c803dd",
}
KEY = "v3-public-1"


def verify():
    import overcooked_ai_py.mdp.overcooked_mdp as mdp
    from pathlib import Path

    root = LAB / "src/overcooked/src"
    assert Path(mdp.__file__).resolve().is_relative_to(root.resolve())
    for path, signature in BLOBS.items():
        buf = (root / path).read_bytes()
        if hashlib.sha1(f"blob {len(buf)}\0".encode() + buf).hexdigest() != signature:
            raise RuntimeError(path)


def demos(layout):
    seed_all(42)
    mdp = c.OvercookedGridworld.from_layout_name(layout)
    x, y = c.examples(mdp, layout)
    print(
        layout,
        len(x),
        y.bincount().tolist(),
        kitchen.demonstrations(layout)[0].shape,
        flush=True,
    )


def prepare(args):
    seed, layout = args
    seed_all(seed)
    j = Job("04", "dev", seed, 0, (), KEY)
    mdp = c.OvercookedGridworld.from_layout_name(layout)
    kit = c.Kitchen(mdp)
    c.clone(j, mdp, layout)
    base = kitchen.warmup(layout, seed)
    save(j.base / KEY / f"actor-{seed}-{layout}.pt", base.state_dict())
    for name in ["FCP", "MEP"]:
        c.population(j, kit, base, name)
    print("ready", seed, layout, flush=True)


if __name__ == "__main__":
    verify()
    with ProcessPoolExecutor(12) as pool:
        list(pool.map(demos, c.LAYOUTS))
        list(pool.map(prepare, [(s, l) for s in SEEDS for l in c.LAYOUTS]))
