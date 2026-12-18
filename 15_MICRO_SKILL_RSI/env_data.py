import time

import torch

from suite4.worlds import actor, tasks


def split(j):
    return actor.old.games("train")[: j.k], actor.old.games("valid_train")[:8], tasks(j)


def latency(a, skill):
    ids = a.tok.encode(skill, add_special_tokens=False)
    x = torch.tensor([ids], device="cuda")
    with torch.inference_mode():
        torch.cuda.synchronize()
        start = time.perf_counter()
        a.net(x, use_cache=False, logits_to_keep=1)
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start)
