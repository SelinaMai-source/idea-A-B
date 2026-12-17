"""Interrupt a temporary replay of one real leader and compare all checkpoint state."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from realv2.core import ROOT, read, write
from realv2.panel import basc_study as study
from realv2.panel import common, cook


class CheckpointReached(Exception):
    pass


def same(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def main():
    key = study.key_for(study.sources())
    job = study.jobs("dev", key)[0]
    layout = cook.LAYOUTS[0]
    common.seed_all(job.seed)
    kit = cook.Kitchen(cook.OvercookedGridworld.from_layout_name(layout))
    anchor = cook.clone(job, kit.mdp, layout)
    base = cook.net(cook.DIM)
    base.load_state_dict(common.restore(job.folder / layout / "initial.pt"))
    expected = common.restore(
        cook.cell(job, layout, cook.FULL, cook.PRIMARY) / "train.pt"
    )
    if expected["step"] != cook.CONFIG[job.phase]:
        raise RuntimeError("Need a complete reference job")

    def interrupt(path, state):
        common.save(path, state)
        raise CheckpointReached

    with TemporaryDirectory() as temp:
        path = Path(temp) / "train.pt"
        choice = read(job.base / key / "selection.json")["choice"]
        args = job, kit, base, anchor, cook.FULL, cook.PRIMARY, path, choice
        try:
            with patch.object(cook, "save", side_effect=interrupt):
                cook.train(*args)
        except CheckpointReached:
            before = common.restore(path)
        if before["step"] != 12:
            raise RuntimeError("Missing restart point")
        bot, _ = cook.train(*args)
        actual = common.restore(path)
        if not same(expected, actual):
            raise ValueError("Interrupted training changed the result")

        encoded = 0
        initial = cook.human_input

        def checked(kit, state, i):
            nonlocal encoded
            x = initial(kit, state, i)
            if not (x == cook.encode(kit.mdp, state)[i]).all():
                raise ValueError(f"Encoding mismatch at step {state.timestep}")
            encoded += 1
            return x

        partner_updates = {}
        for learner in cook.HUMANS:
            with (
                patch.object(cook, "human_input", side_effect=checked),
                patch.object(cook, "adapt", wraps=cook.adapt) as adapt,
            ):
                chain = cook.deploy(job, kit, bot, anchor, learner, 0.2, 0, 0)
            if (
                read(
                    cook.cell(job, layout, cook.FULL, cook.PRIMARY)
                    / (learner + "-0.2-0-0.json")
                )
                != chain
            ):
                raise ValueError("Deployment changed")
            partner = adapt.call_args_list[0].args[0]
            if (
                adapt.call_count != 10 * cook.HORIZON
                or any(call.args[0] is not partner for call in adapt.call_args_list)
                or same(partner.state_dict(), anchor.state_dict())
            ):
                raise ValueError("Partner did not persist or adapt")
            partner_updates[learner] = adapt.call_count
    proof = {
        "protocol": key,
        "stage": "04",
        "phase": "dev",
        "layout": layout,
        "seed": job.seed,
        "choice": choice,
        "checkpoint": before["step"],
        "end": actual["step"],
        "equal": list(expected),
        "deployment_equal_per_proxy": len(chain),
        "checked_views": encoded,
        "updates_per_persistent_partner": partner_updates,
    }
    write(ROOT / "04_BASC/results/v2/replay.json", proof)
    print(proof)


if __name__ == "__main__":
    main()
