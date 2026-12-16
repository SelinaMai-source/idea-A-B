from copy import deepcopy
import math
import torch
from torch.nn.functional import cosine_similarity, dropout
from .env_data import evaluate
from .method import anchor


def prob(model, x):
    a = model(x)
    return a / a.sum(1, keepdim=True)


def entropy(p):
    return -(p * p.log()).sum(1)


def run(name, d, c):
    model = deepcopy(d["model"])
    params = list(model.norm.parameters())
    opt = torch.optim.Adam(params, lr=c["adapt_lr"])
    teacher = deepcopy(model).requires_grad_(False)
    memory = None
    average = None
    updates = 0
    predictions = []
    for x in d["x"].split(c["batch"]):
        p = prob(model, x)
        losses = entropy(p)
        predictions.append(p.detach())
        if name == "Source-Only":
            continue
        if name == "TENT":
            loss = losses.mean()
        elif name == "CoTTA":
            with torch.no_grad():
                confident = prob(d["model"], x).max(1).values > 0.8
                target = torch.stack(
                    [prob(teacher, dropout(x, 0.1)) for _ in range(4)]
                ).mean(0)
                target = torch.where(confident[:, None], prob(teacher, x), target)
            predictions[-1] = target
            loss = -(target * p.log()).sum(1).mean()
        elif name == "EATA":
            margin = 0.8 * math.log(7)
            good = losses < margin
            if memory is not None:
                good &= cosine_similarity(p, memory[None]) < 0.95
            if not good.any():
                continue
            seen = p[good].detach().mean(0)
            memory = seen if memory is None else 0.9 * memory + 0.1 * seen
            loss = (losses[good] * (margin - losses[good].detach()).exp()).mean() + c[
                "anchor"
            ] * anchor(model, d)
        elif name == "SAR":
            good = losses < 0.8 * math.log(7)
            if not good.any():
                continue
            gradients = torch.autograd.grad(losses[good].mean(), params)
            scale = 0.05 / (sum(g.square().sum() for g in gradients).sqrt() + 1e-10)
            with torch.no_grad():
                for w, g in zip(params, gradients):
                    w.add_(scale * g)
            high = entropy(prob(model, x))
            reliable = good & (high < 0.8 * math.log(7))
            opt.zero_grad()
            if reliable.any():
                high[reliable].mean().backward()
            with torch.no_grad():
                for w, g in zip(params, gradients):
                    w.sub_(scale * g)
            if reliable.any():
                opt.step()
                updates += 1
                h = high[reliable].mean().item()
                average = h if average is None else 0.9 * average + 0.1 * h
                if average < 0.2:
                    model.load_state_dict(d["model"].state_dict())
                    opt.state.clear()
                    average = None
            continue
        else:
            raise KeyError(name)
        opt.zero_grad()
        loss.backward()
        opt.step()
        updates += 1
        if name == "CoTTA":
            with torch.no_grad():
                for init, v, w in zip(
                    d["model"].norm.parameters(), params, teacher.norm.parameters()
                ):
                    w.lerp_(v, 0.01)
                    v.copy_(torch.where(torch.rand_like(v) < 0.01, init, v))
    return evaluate(torch.cat(predictions).numpy(), d["y"], updates)
