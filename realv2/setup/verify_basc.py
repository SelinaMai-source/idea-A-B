"""Interrupt and replay one real dev training job in a temporary directory."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from realv2.core import ROOT, digest, write
from realv2.panel import common, cook, run


class CheckpointReached(Exception):
    pass


def main():
    key = digest(json.dumps(run.fingerprint("04"), sort_keys=True))[:16]
    job = common.Job("04", "dev", 42, 0, (), key)
    layout = cook.LAYOUTS[0]
    mdp = cook.OvercookedGridworld.from_layout_name(layout)
    common.seed_all(job.seed)
    base = cook.clone(job, mdp, layout)
    dest = Path(layout) / (cook.FULL + ".pt")
    expected = common.restore(job.folder / dest)
    if expected["step"] != 24:
        raise RuntimeError("Need a completed first dev job")

    def interrupt(path, state):
        common.save(path, state)
        raise CheckpointReached

    with TemporaryDirectory() as temp, patch.object(common, "LAB", Path(temp)):
        args = (
            job,
            layout,
            mdp,
            base,
            cook.FULL,
            set(),
        )
        try:
            with patch.object(cook, "save", side_effect=interrupt):
                cook.train(*args)
        except CheckpointReached:
            before = common.restore(job.folder / dest)
        if before["step"] != 6:
            raise RuntimeError("Missing restart point")
        cook.train(*args)
        actual = common.restore(job.folder / dest)
    if any(actual[k] != expected[k] for k in ("step", "payoff", "lag", "new")):
        raise ValueError("Non-tensor state differs")
    if not all(torch.equal(v, actual["bot"][k]) for k, v in expected["bot"].items()):
        raise ValueError("Weights differ")
    proof = {
        "protocol": key,
        "stage": "04",
        "phase": "dev",
        "layout": layout,
        "seed": job.seed,
        "checkpoint": before["step"],
        "end": actual["step"],
        "tensors_equal": len(actual["bot"]),
        "dual_equal": True,
    }
    write(ROOT / "reports/v2/basc_resume.json", proof)
    print(proof)


if __name__ == "__main__":
    main()
