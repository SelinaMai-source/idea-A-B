"""A-DOS on real logs. The intervention target is the next logged deadlock
or MELD anger label. Utilities describe timing, not a causal effect of help.
Nested draws resample real suffixes conditional on observed decision prefixes.
The dual bounds the finite empirical process with this filtration only."""

import gc
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from realv2.core import LAB, chat, digest

from .common import average, restore, save, seed_all
from .cook import actions, logs

T = 4
FULL = "A-DOS-v2"
BASELINES = ("Fixed-Threshold", "Single-Step", "Sliding-GRU", "ReAct-Proactive")
OPTIONAL = ("History", "Wait-Cost", "Lookahead")
METRICS = {"auc": 1, "utility": 1, "premature": -1, "dual_gap": -1}
METRICS.update(
    {
        f"{stream}/{k}": direction
        for stream in ("cook", "meld")
        for k, direction in METRICS.items()
    }
)
ABL = {"History": "No-History", "Wait-Cost": "No-Wait-Cost", "Lookahead": "Myopic"}


def streams(name, part):
    records = []
    if name == "meld":
        data = pd.read_csv(LAB / f"data/meld/{part}.csv")
        for _, group in data.groupby("Dialogue_ID"):
            d = group.sort_values("Utterance_ID").reset_index(drop=True)
            # Start at a neutral turn with four observed decisions and one future turn.
            for start in range(len(d) - T):
                if d.Emotion.iloc[start] != "neutral":
                    continue
                rows = d.iloc[start : start + T + 1]
                obs = [f"{r.Speaker} says {r.Utterance}" for r in rows.itertuples()]
                event = [r.Emotion == "anger" for r in rows.itertuples()]
                records.append((obs[:T], event[1:]))
                break
    else:
        for year in (2019, 2020):
            data = logs(year, "test" if part == "test" else "train")
            for uid, group in data.groupby("trial_id"):
                if part != "test" and (
                    int(digest(f"{year}-{uid}")[:8], 16) % 5 == 0
                ) != (part == "dev"):
                    continue
                d = group.sort_values("cur_gameloop")
                seq = []
                for row in d.itertuples():
                    state = json.loads(row.state)
                    pos = tuple(tuple(p["position"]) for p in state["players"])
                    held = tuple(
                        (p.get("held_object") or {}).get("name")
                        for p in state["players"]
                    )
                    seq.append(
                        (
                            pos,
                            held,
                            actions(row.joint_action),
                            float(row.reward),
                            row.layout_name,
                        )
                    )
                for i in range(0, len(seq) - 10 * (T + 1) + 1, 10 * (T + 1)):
                    obs, events = [], []
                    for j in range(i, i + 10 * (T + 1), 10):
                        block = seq[j : j + 10]
                        cells = len({s[0] for s in block})
                        objects = len({s[1] for s in block})
                        moves = sum(a < 4 for s in block for a in s[2])
                        reward = sum(s[3] for s in block)
                        obs.append(
                            f"Kitchen {block[0][4]}. In 10 frames the pair attempted {moves} moves, occupied {cells} joint positions, held {objects} item configurations and scored {reward:g}. Now at {block[-1][0]}, holding {block[-1][1]}."
                        )
                        events.append(
                            cells <= 2 and objects == 1 and reward == 0 and moves >= 4
                        )
                    records.append((obs[:T], events[1:]))
    if not records:
        raise ValueError(f"No {name} records in {part}")
    x, y = zip(*records, strict=True)
    return list(x), np.asarray(y, bool)


def vl():
    from transformers import (
        AutoTokenizer,
        BitsAndBytesConfig,
        Qwen2_5_VLForConditionalGeneration,
    )

    path = LAB / "models/qwen-vl"
    tok = AutoTokenizer.from_pretrained(
        path, padding_side="left", local_files_only=True
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    ).eval()
    model.requires_grad_(False)
    return model, tok


@torch.inference_mode()
def features(job, name, part, holder):
    rows, y = streams(name, part)
    flat = [(s, t) for s in rows for t in range(T)]
    root = job.base / job.key / "frozen" / name / part
    vectors, react = [], []
    for i in range(0, len(flat), 16):
        chunk = flat[i : i + 16]
        path = root / f"{i}.pt"
        fingerprint = digest(json.dumps(chunk))
        if not path.exists():
            if not holder:
                holder.extend(vl())
            model, tok = holder

            def batch(texts, tok=tok):
                ids = [chat(tok, x) for x in texts]
                return tok.pad(
                    {"input_ids": ids}, padding=True, return_tensors="pt"
                ).to("cuda")

            inp = batch([s[t] for s, t in chunk])
            z = model(**inp, use_cache=False, output_hidden_states=True).hidden_states[
                -1
            ][:, -1]
            z = F.normalize(z.float()).cpu()
            scores = []
            if part != "train":
                hazard = "anger" if name == "meld" else "continued blocked movement"
                prompts = [
                    f"Observe this stream in order. Reason briefly whether {hazard} is imminent and help is needed now. End with one action, WAIT or INTERVENE.\n"
                    + "\n".join(s[: t + 1])
                    for s, t in chunk
                ]
                inp = batch(prompts)
                out = model.generate(
                    **inp, max_new_tokens=72, do_sample=False, use_cache=True
                )
                text = tok.batch_decode(
                    out[:, inp.input_ids.size(1) :], skip_special_tokens=True
                )
                scores = [
                    float(a.upper().rfind("INTERVENE") > a.upper().rfind("WAIT"))
                    for a in text
                ]
            save(path, {"fingerprint": fingerprint, "z": z, "react": scores})
            if i % 160 == 0:
                job.event(f"{name}/{part} features {i}/{len(flat)}")
        d = restore(path)
        if d["fingerprint"] != fingerprint:
            raise RuntimeError("Changed observations")
        vectors.append(d["z"])
        react += d["react"]
    return torch.cat(vectors).reshape(len(y), T, -1), y, np.array(react).reshape(-1, T)


def payoff(y, wait=0.06):
    times = np.arange(T + 1)
    first = np.where(y.any(1), y.argmax(1), T)
    delta = first[:, None] - times
    # Last action is to abstain. Penalties depend on the actual first event.
    r = np.where(
        delta == 0, 1.0, np.where(delta == 1, 0.35, np.where(delta > 1, -0.5, -1.0))
    )
    r[first == T, :] = -0.5
    r[:, -1] = np.where(first == T, 0.0, -1.0)
    return r - wait * np.minimum(first[:, None], times) * (first[:, None] < T)


class Head(nn.Module):
    def __init__(self, n, history):
        super().__init__()
        self.history = history
        self.h = (
            nn.GRU(n, 48, batch_first=True)
            if history
            else nn.Sequential(nn.Linear(n, 48), nn.Tanh())
        )
        self.out = nn.Linear(48, 1)

    def forward(self, x):
        z = self.h(x)
        return self.out(z[0] if self.history else z).squeeze(-1)


def fit(x, y, z, seed, mode, removed, rev):
    seed_all(seed)
    history = mode != "Single-Step" and "History" not in removed
    model = Head(x.size(-1), history)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    wait = 0 if "Wait-Cost" in removed else (0.06, 0.04, 0.08)[rev]
    u = torch.tensor(payoff(y, wait), dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.float32)
    for _ in range(18 + 4 * rev):
        for idx in torch.randperm(len(x)).split(64):
            logit = model(x[idx])
            risk = F.binary_cross_entropy_with_logits(
                logit, labels[idx], pos_weight=torch.tensor(5.0)
            )
            if mode in ("Single-Step", "Sliding-GRU"):
                loss = risk
            elif "Lookahead" in removed:
                loss = -(logit.sigmoid() * u[idx, :T]).mean() + 0.15 * risk
            else:
                stop = logit.sigmoid()
                survive = torch.cat(
                    [torch.ones_like(stop[:, :1]), (1 - stop).cumprod(1)], 1
                )
                prob = torch.cat([survive[:, :T] * stop, survive[:, -1:]], 1)
                loss = -(prob * u[idx]).sum(1).mean() + 0.15 * risk
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return model(z).sigmoid().numpy()


def dual_bound(scores, r, seed):
    # Empirical tree generated by the four observed binary stop decisions.
    # Each node projects realized timing utility onto the observed prefix.
    # Backward induction provides adapted continuation estimates. Independently
    # sample real child indices at each node for nested conditional expectations.
    ids = np.cumsum((scores >= 0.5) * (2 ** np.arange(T)), axis=1)
    ids = np.column_stack([ids, ids[:, -1]])
    value = np.zeros_like(r)
    reward = np.zeros_like(r)
    nodes = []
    for t in range(T + 1):
        groups = defaultdict(list)
        for i, k in enumerate(ids[:, t]):
            groups[k].append(i)
        nodes.append(list(groups.values()))
    for t in reversed(range(T + 1)):
        for group in nodes[t]:
            reward[group, t] = r[group, t].mean()
            value[group, t] = (
                reward[group, t]
                if t == T
                else max(reward[group[0], t], value[group, t + 1].mean())
            )
    rng = np.random.default_rng(seed)
    increments = np.zeros_like(r)
    for t in range(T):
        for group in nodes[t]:
            draws = rng.choice(group, size=(len(group), 256), replace=True)
            raw = value[group, t + 1] - value[draws, t + 1].mean(1)
            # Project back onto zero empirical conditional mean so this finite
            # nested realization remains a martingale under the empirical law.
            increments[group, t + 1] = raw - raw.mean()
    upper = (reward - increments.cumsum(1)).max(1).mean()
    exact = value[:, 0].mean()
    if upper + 1e-9 < exact:
        raise ArithmeticError("Empirical dual below Snell envelope")
    return float(upper), float(exact)


def evaluate(scores, y, seed):
    r = payoff(y)
    event = np.where(y.any(1), y.argmax(1), T)

    def decide(threshold):
        b = scores >= threshold
        return np.where(b.any(1), b.argmax(1), T)

    chosen = decide(0.5)
    safe = event == T
    if safe.all() or not safe.any():
        raise ValueError("No event or no controls")
    curve = []
    for q in np.r_[np.inf, np.unique(scores)[::-1]]:
        a = decide(q)
        curve.append(
            [
                (a[safe] < T).mean(),
                ((a[~safe] <= event[~safe]) & (a[~safe] >= event[~safe] - 1)).mean(),
            ]
        )
    x, z = np.array(curve).T
    # Best timely intervention probability attainable subject to each
    # interruption budget. Retain the raw path AUC separately.
    budgets, first = np.unique(x, return_index=True)
    frontier = np.maximum.accumulate(np.maximum.reduceat(z, first))
    utility = float(r[np.arange(len(r)), chosen].mean())
    bound, value = dual_bound(scores, r, seed)
    return {
        "auc": float(np.trapezoid(frontier, budgets)),
        "threshold_path_auc": float(np.trapezoid(z, x)),
        "utility": utility,
        "premature": float((chosen < event).mean()),
        "dual_gap": bound - utility,
        "exact_tree_gap": value - utility,
        "event_rate": float((~safe).mean()),
        "cases": len(y),
    }


def run(job):
    holder = []
    results = defaultdict(list)
    for name in ("cook", "meld"):
        x, y, _ = features(job, name, "train", holder)
        z, events, react = features(job, name, job.phase, holder)
        mu = x.mean((0, 1))
        scale = x.std((0, 1)).clamp_min(1e-5)
        x, z = (x - mu) / scale, (z - mu) / scale
        methods = [
            FULL,
            *BASELINES,
            *[v for k, v in ABL.items() if k not in job.removed],
        ]
        for m in methods:
            if m == "ReAct-Proactive":
                scores = react
            elif m == "Fixed-Threshold":
                pos = x[torch.tensor(y)].mean(0)
                neg = x[torch.tensor(~y)].mean(0)
                scores = torch.sigmoid(
                    (z - (pos + neg) / 2) @ (pos - neg) / len(pos) ** 0.5
                ).numpy()
            else:
                removed = set(job.removed) | {k for k, v in ABL.items() if v == m}
                scores = fit(
                    x,
                    y,
                    z,
                    job.seed,
                    m,
                    removed if m not in BASELINES else set(),
                    job.rev if m not in BASELINES else 0,
                )
            stats = evaluate(scores, events, job.seed)
            results[m].append((name, stats))
    holder.clear()
    gc.collect()
    return {
        k: {
            **average(r for _, r in rows),
            **{n + "/" + m: v for n, r in rows for m, v in r.items()},
        }
        for k, rows in results.items()
    }


def gate(means, removed):
    return [
        k
        for k, m in ABL.items()
        if k not in removed
        and any(
            direction * (means[FULL][n + "/" + metric] - means[m][n + "/" + metric])
            <= 0
            for metric, direction in METRICS.items()
            if "/" not in metric
            for n in ("cook", "meld")
        )
    ]
