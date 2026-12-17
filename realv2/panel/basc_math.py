"""Linear response for minimized leader and follower losses."""

import torch


def neumann(vector, hvp, eta, damping, steps):
    v = [x.detach() for x in vector]
    result = [torch.zeros_like(x) for x in v]
    for _ in range(steps):
        h = hvp(v)
        result = [s + eta * x for s, x in zip(result, v, strict=True)]
        v = [x - eta * (y + damping * x) for x, y in zip(v, h, strict=True)]
    return result


def magnitude(v):
    return torch.stack([x.square().sum() for x in v]).sum().sqrt()


def trust(v, scale, limit=1.0):
    norm = magnitude(v)
    factor = scale / torch.clamp(norm * (scale / limit), min=1.0)
    return [x * factor for x in v]


def correction(follower, response):
    # Both inputs use gradients of losses, not utilities.
    return -sum((g * r.detach()).sum() for g, r in zip(follower, response, strict=True))
