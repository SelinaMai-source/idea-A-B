"""Restart within iterative PyTorch training at the last committed optimization round."""

import os
from pathlib import Path
import torch


def rounds(tag, n, networks, opt, gen=None):
    root = os.environ.get("CONTROLLED_CHECKPOINT")
    path = Path(root) / (tag + ".pt") if root else None
    start = 0
    if path and path.is_file():
        obj = torch.load(path, map_location="cpu", weights_only=True)
        for net, params in zip(networks, obj["weights"], strict=True):
            if isinstance(net, torch.Tensor):
                net.data.copy_(params)
            else:
                net.load_state_dict(params)
        opt.load_state_dict(obj["optimizer"])
        torch.set_rng_state(obj["rng"])
        if gen is not None:
            gen.bit_generator.state = obj["numpy"]
        start = obj["step"]
        if not 0 <= start <= n:
            raise ValueError("invalid optimizer step")
    for step in range(start, n):
        yield step
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            obj = {
                "weights": [
                    t.detach().clone()
                    if isinstance(t, torch.Tensor)
                    else t.state_dict()
                    for t in networks
                ],
                "optimizer": opt.state_dict(),
                "rng": torch.get_rng_state(),
                "step": step + 1,
                "numpy": None if gen is None else gen.bit_generator.state,
            }
            tmp = path.with_suffix(".tmp")
            torch.save(obj, tmp)
            tmp.replace(path)
