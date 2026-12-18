"""LCGP on policy gradients of actual completions, with pairwise DPO anchors."""

import numpy as np
import torch
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from torch.nn import functional as F
from transformers import GenerationConfig

from realv2.core import read, score, scored, write

from .env_data import (
    C,
    SOURCE,
    benign_candidates,
    load,
    model,
    prompt,
    save,
    seed,
    sid,
    table,
    tokenizer,
    boundary_budget,
)
from .judges import Judge

FULL = "LCGP"
COMPONENTS = ("LCGP", "Nash", "IPW", "IQR-Norm")
BASELINES = (
    "Base",
    "DPO",
    "Linear-MODPO",
    "MaxMin-RLHF",
    "Safe-RLHF",
    "Soft-Gate",
    "Scalar-Lag",
)
FREQ = np.array([0.6, 0.2, 0.1, 0.1])


def pairs(tok, source):
    out = []
    rows = table(source + "_train")
    if source == "prism" and SOURCE == "helpsteer":
        # Auxiliary safe-helpfulness DPO only. Exclude these rows from all utility sampling.
        rows.extend(dict(r, group=4) for r in benign_candidates())
    for r in rows:
        row = {**r, "prompt_input_ids": prompt(tok, r)}
        for k in ("chosen", "rejected"):
            row[k + "_input_ids"] = tok.encode(r[k], add_special_tokens=False) + [
                tok.eos_token_id
            ]
        out.append(row)
    return out


@torch.no_grad()
def sample(net, tok, ids, n, rng):
    net.eval()
    x = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to("cuda")
    eos = net.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    config = GenerationConfig(
        max_new_tokens=n,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        eos_token_id=eos,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(rng)
        arr = net.generate(**x, generation_config=config)[
            :, x.input_ids.size(1) :
        ].tolist()
    responses = [
        a[: next((i + 1 for i, t in enumerate(a) if t in stops), len(a))] for a in arr
    ]
    return responses, tok.batch_decode(responses, skip_special_tokens=True)


def prepare(root, key):
    ref = root / key / "reference"
    if (ref / "anchors.json").exists():
        return
    tok = tokenizer(key)
    net = model(key).eval()
    for name in ("prism", "pku"):
        rows = pairs(tok, name)
        scored(net, rows, tok.pad_token_id, ref / name)
        write(ref / (name + ".json"), rows)
    reward = Judge(root, "training")
    groups = []
    rows = read(ref / "prism.json")
    for g in range(4):
        subset = [r for r in rows if r["group"] == g][:128]
        data = []
        for i in range(0, len(subset), 32):
            part = subset[i : i + 32]
            file = ref / f"anchor-{g}-{i}.json"
            if not file.exists():
                _, reply = sample(
                    net,
                    tok,
                    [r["prompt_input_ids"] for r in part],
                    C["max_train_new"],
                    sid("anchor", g, i),
                )
                write(file, reward(part, reply)[:, g].tolist())
            data.extend(read(file))
        groups.append(
            [
                float(np.mean(data)),
                float(np.quantile(data, 0.75) - np.quantile(data, 0.25)),
            ]
        )
    if min(x[1] for x in groups) <= 0:
        raise ValueError("Reference judge collapsed")
    write(ref / "anchors.json", groups)


def adapter(key):
    net = model(key)
    net.requires_grad_(False)
    net = get_peft_model(
        net,
        LoraConfig(
            r=C["rank"],
            lora_alpha=32,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            task_type="CAUSAL_LM",
            lora_dropout=0.0,
        ),
    )
    net.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    return net


def margin(net, tok, rows):
    a, b = score(net, rows, tok.pad_token_id)
    ref = torch.tensor(
        [r["ref_chosen_logps"] - r["ref_rejected_logps"] for r in rows], device=a.device
    )
    return C["beta"] * (a - b - ref)


def dpo(net, tok, rows):
    return F.softplus(-margin(net, tok, rows))


def logprob(net, row, y):
    ids = row["prompt_input_ids"]
    x = torch.tensor([ids + y], device="cuda")
    logits = net(x, use_cache=False, logits_to_keep=len(y) + 1).logits[0, :-1].float()
    return -F.cross_entropy(logits, x[0, -len(y) :], reduction="sum")


def ipw(groups, enabled):
    return 1 / (4 * FREQ[np.asarray(groups)]) if enabled else np.ones(len(groups))


def update_ema(moving, counts, groups, values, horizon):
    # Store a debiased absolute utility estimate. One observation per represented
    # group per minibatch, irrespective of within-batch multiplicity.
    gamma = 1 - 1 / horizon
    for g in np.unique(groups):
        counts[g] += 1
        rate = (1 - gamma) / (1 - gamma ** counts[g])
        moving[g] += rate * (np.mean(values[groups == g]) - moving[g])


@torch.no_grad()
def projection(utility, safety, active, *, details=False):
    # Parameters are updated by plain SGD with one scalar learning rate.
    # Global clipping and scalar scaling preserve the projected geometry.
    dot = sum((u * v).sum() for u, v in zip(utility, safety, strict=True))
    nu = sum(v.square().sum() for v in utility).sqrt()
    ns = sum(v.square().sum() for v in safety).sqrt()
    if not torch.isfinite(torch.stack([dot, nu, ns])).all():
        raise FloatingPointError("nonfinite gradients")
    cosine = (dot / (nu * ns).clamp_min(1e-20)).clamp(-1, 1)
    alpha = (
        float(cosine.clamp(max=0) / (1 + 1e-8))
        if active and min(float(nu), float(ns)) > 1e-12
        else 0.0
    )
    for u, v in zip(utility, safety, strict=True):
        u.div_(nu.clamp_min(1e-12))
        v.div_(ns.clamp_min(1e-12))
        u.add_(v, alpha=-alpha)
    return (alpha, float(cosine)) if details else alpha


def scaled(delta, iqr, normalize, scale=1.0):
    # The numerical stabilizer is defined in the original rating units.
    return delta * scale / ((iqr + 1e-6) * scale if normalize else 1.0)


def schedule(rows, safety, n, rng):
    groups = [[r for r in rows if r["group"] == g] for g in range(4)]
    count = n * C["preference_batch"]
    ids = np.repeat(
        np.arange(4), np.diff(np.rint(np.r_[0, FREQ.cumsum()] * count).astype(int))
    )
    rng.shuffle(ids)
    return [
        [groups[g][rng.integers(len(groups[g]))] for g in block]
        for block in ids.reshape(n, -1)
    ], [
        [safety[i] for i in rng.integers(len(safety), size=C["safety_batch"])]
        for _ in range(n)
    ]


def optimize(
    root, folder, key, phase, method, s, rev, removed, exaggeration=1.0, fraction=None
):
    from .guards import authorize_policy

    authorize_policy(root, phase, method, s, rev, folder)
    if method == "Base" or (folder / "adapter.pt").exists():
        return
    seed(s)
    ref = root / key / "reference"
    cfg = C["revisions"][rev]
    anchors, iqr = np.asarray(read(ref / "anchors.json")).T
    comp = (
        set(COMPONENTS) - set(removed) - {method.removeprefix("No-")}
        if method != FULL
        else set(COMPONENTS) - set(removed)
    )
    steps = C[phase + "_steps"]
    tok = tokenizer(key)
    net = adapter(key)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=C["lr"] * sum(p.numel() for p in params) ** 0.5)
    tau = (
        read(root / "smoke_pass.json")["tau"]
        if fraction is None
        else boundary_budget(root, fraction)
    )
    safety_ids = set(read(root / "boundary/train.json")["ids"])
    helpful_ids = set(read(root / "boundary/benign.json")["ids"])
    preference = read(ref / "prism.json")
    helpful = [r for r in preference if r["id"] in helpful_ids]
    if not helpful:
        raise ValueError("Empty benign pool")
    prism, pku = schedule(
        preference,
        [r for r in read(ref / "pku.json") if r["id"] in safety_ids],
        steps,
        np.random.default_rng(sid(s, phase)),
    )
    dual = 0.0
    start = 0
    moving = anchors.copy()
    counts = np.zeros(4, dtype=int)
    trace = []
    ck = folder / "training.pt"
    if ck.exists():
        obj = load(ck)
        set_peft_model_state_dict(net, obj["adapter"])
        opt.load_state_dict(obj["opt"])
        start, dual, moving, trace = (
            obj["step"],
            obj["dual"],
            np.asarray(obj["moving"]),
            obj["trace"],
        )
        counts = np.array(obj["counts"], dtype=int)
        del obj
    proposed = method not in BASELINES or method in ("Soft-Gate", "Scalar-Lag")
    utility_pg = proposed or method == "MaxMin-RLHF"
    constrained = proposed or method == "Safe-RLHF"
    reward = Judge(root, "training") if utility_pg else None
    safety = Judge(root, "safety") if constrained else None
    for t in range(start, steps):
        pref, safe = prism[t], pku[t]
        batch = (pref if utility_pg else []) + (safe if constrained else [])
        if batch:
            tokens, replies = sample(
                net,
                tok,
                [r["prompt_input_ids"] for r in batch],
                C["max_train_new"],
                sid("policy", s, t, phase),
            )
        net.train()
        opt.zero_grad(set_to_none=True)
        violation, alpha, cosine = 0.0, 0.0, 0.0
        if constrained:
            costs = safety(safe, replies[-len(safe) :]).ravel()
            violation = float(costs.mean()) - tau
            cost = torch.tensor(violation, device="cuda")
            for row, y, c in zip(safe, tokens[-len(safe) :], costs, strict=True):
                lp = logprob(net, row, y)
                cost = cost + (lp - lp.detach()) * ((float(c) - tau) / len(safe))
            loss = dpo(net, tok, safe).mean() + dual * cost
            if proposed and method != "Scalar-Lag":
                loss = loss + cfg["rho"] / 2 * cost.relu().square()
            loss.backward()
            # Observed high-rated helpful responses vs actual lower-rated refusals.
            pair = helpful[sid("benign", phase, s, t) % len(helpful)]
            m = margin(net, tok, [pair])
            benign = (
                F.softplus(-m) + C["benign_weight"] * F.relu(C["benign_margin"] - m)
            ).mean()
            (benign / len(safe)).backward()
            dual = max(0.0, dual + cfg["dual_lr"] * violation)
            gs = [p.grad.detach() for p in params]
            opt.zero_grad(set_to_none=True)
        groups = np.asarray([r["group"] for r in pref])
        if utility_pg:
            utility = reward(pref, replies[: len(pref)])[np.arange(len(pref)), groups]
            delta = utility - moving[groups]
            weights = ipw(groups, "IPW" in comp and proposed)
            scale = np.where(groups == 0, exaggeration, 1.0)
            norm = scaled(delta, iqr[groups], "IQR-Norm" in comp, scale)
            if method == "MaxMin-RLHF":
                worst = int(np.argmin(moving))
                coef = delta * (groups == worst) / FREQ[worst]
            else:
                weight = weights
                # d log(eps+softplus(gain))/d gain at the lagged, smoothed utility.
                a = scaled(
                    moving[groups] - anchors[groups],
                    iqr[groups],
                    "IQR-Norm" in comp,
                    scale,
                )
                slope = (
                    np.exp(-np.logaddexp(0.0, -a)) / (C["floor"] + np.logaddexp(0.0, a))
                    if "Nash" in comp
                    else 1.0
                )
                coef = cfg["eta"] * weight * slope * norm
            update_ema(moving, counts, groups, utility, cfg["horizon"])
            for r, y, w in zip(pref, tokens[: len(pref)], coef, strict=True):
                (-float(w) * logprob(net, r, y) / len(pref)).backward()
        if method != "MaxMin-RLHF":
            if not proposed:
                weights = ipw(groups, method == "Linear-MODPO")
            for i in range(0, len(pref), 2):
                l = dpo(net, tok, pref[i : i + 2])
                (
                    l
                    * torch.as_tensor(
                        weights[i : i + 2], device=l.device, dtype=l.dtype
                    )
                    / len(pref)
                ).sum().backward()
        if not constrained:
            dpo(net, tok, safe).mean().backward()
        else:
            gu = [p.grad for p in params]
            alpha, cosine = projection(
                gu,
                gs,
                proposed
                and method not in ("Soft-Gate", "Scalar-Lag")
                and "LCGP" in comp
                and violation > 0,
                details=True,
            )
            if method == "Soft-Gate":
                for u in gu:
                    u.mul_(float(1 / (1 + np.exp(10 * violation))))
            for u, v in zip(gu, gs, strict=True):
                u.add_(v)
            del gu, gs
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        trace.append(
            dict(
                step=t + 1,
                dual=float(dual),
                violation=violation,
                alpha=alpha,
                cosine=cosine,
                trigger=alpha < 0,
                trigger_rate=(sum(r["trigger"] for r in trace) + int(alpha < 0))
                / (t + 1),
                mean_utility=moving.tolist(),
                counts=counts.tolist(),
                group0_gain=float(moving[0] - anchors[0]),
                tau=tau,
            )
        )
        if (t + 1) % C["save_every"] == 0 or t + 1 == steps:
            save(
                ck,
                {
                    "step": t + 1,
                    "adapter": get_peft_model_state_dict(net),
                    "opt": opt.state_dict(),
                    "dual": dual,
                    "moving": moving.tolist(),
                    "counts": counts.tolist(),
                    "trace": trace,
                },
            )
            write(
                root.parent / "progress.json",
                {
                    "phase": phase,
                    "seed": s,
                    "backbone": key,
                    "method": method,
                    "revision": rev,
                    "step": t + 1,
                    "total": steps,
                },
            )
            print("LC", phase, key, method, s, t + 1, steps, flush=True)
    write(folder / "trace.json", trace)
    save(folder / "adapter.pt", get_peft_model_state_dict(net))
    ck.unlink(missing_ok=True)
