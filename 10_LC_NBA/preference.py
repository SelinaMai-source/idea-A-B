"""Frozen neural reward encoders. Only the designated PRISM rater split fits heads."""

from pathlib import Path
import json
import torch
import numpy as np
from transformers import AutoModel
from realv2.core import digest, read, write
from .env_data import (
    MODELS,
    HOME,
    SOURCE,
    DATA,
    table,
    seed,
    sid,
    sha,
    save,
    load,
    tokenizer,
    display,
)


def folder():
    key = digest(
        sha(Path(__file__))
        + sha(DATA / "prism_judge.json")
        + sha(MODELS["q3"] / "config.json")
        + sha(MODELS["q7"] / "config.json")
    )[:16]
    return HOME / "preference" / key


class Encoder:
    def __init__(self, key):
        self.tok = tokenizer(key)
        self.net = (
            AutoModel.from_pretrained(
                MODELS[key],
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                device_map={"": 0},
                attn_implementation="sdpa",
            )
            .eval()
            .requires_grad_(False)
        )

    def ids(self, r, a):
        # The final token and response span contain no ratings or preference labels.
        req = self.tok.encode(display(r), add_special_tokens=False)[-768:]
        ans = self.tok.encode(a, add_special_tokens=False)[:256] or [
            self.tok.eos_token_id
        ]
        before = self.tok.encode(
            "Assess how well the reply addresses the user's request in context. Consider correctness, relevance, clarity and helpfulness.\nConversation:\n",
            add_special_tokens=False,
        )
        sep = self.tok.encode("\nReply:\n", add_special_tokens=False)
        tail = self.tok.encode(
            "\nOverall quality of this reply:", add_special_tokens=False
        )
        return before + req + sep + ans + tail, len(ans), len(tail)

    @torch.inference_mode()
    def encode(self, items):
        pack = self.tok.pad(
            {"input_ids": [a for a, _, _ in items]}, padding=True, return_tensors="pt"
        ).to("cuda")
        h = self.net(**pack, use_cache=False).last_hidden_state
        pooled = torch.stack(
            [
                v[-(n + end) : -end].float().mean(0)
                for v, (_, n, end) in zip(h, items, strict=True)
            ]
        )
        return torch.cat([h[:, -1].float(), pooled], dim=-1).cpu()

    def __call__(self, rows, replies):
        items = [self.ids(r, a) for r, a in zip(rows, replies, strict=True)]
        return torch.cat(
            [self.encode(items[i : i + 8]) for i in range(0, len(items), 8)]
        )


def data():
    rows = table("prism_judge")
    train = table("prism_train")
    if SOURCE == "prism":
        assert not {r["user"] for r in rows} & {r["user"] for r in train}
    assert not {r["id"] for r in rows} & {r["id"] for r in train}
    assert (
        sha(DATA / "prism_judge.json")
        == read(DATA / "audit.json")["prism_judge"]["sha256"]
    )
    return rows


def features(key):
    import gc

    rows = data()
    dest = folder() / key
    if (dest / "vectors.pt").exists():
        return load(dest / "vectors.pt")
    encoder = Encoder(key)
    items = [encoder.ids(r, r[side]) for r in rows for side in ("chosen", "rejected")]
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    parts = []
    for start in range(0, len(order), 128):
        f = dest / f"part-{start}.pt"
        if not f.exists():
            chunk = order[start : start + 128]
            size = 16 if key == "q3" else 8
            vec = torch.cat(
                [
                    encoder.encode([items[i] for i in chunk[b : b + size]])
                    for b in range(0, len(chunk), size)
                ]
            )
            save(f, vec)
        parts.append(load(f))
        print(key, start + len(parts[-1]), len(order), flush=True)
    v = torch.cat(parts)[np.argsort(order)].reshape(len(rows), 2, -1)
    assert torch.isfinite(v).all()
    save(dest / "vectors.pt", v)
    del encoder, parts
    gc.collect()
    torch.cuda.empty_cache()
    return v


def passes(scores):
    return (
        len(scores["by_group"]) == 4
        and min(scores["by_group"]) >= 0.65
        and scores["pair_accuracy"] >= 0.68
    )


def rank_metrics(pred, groups):
    win = (pred[:, 0] > pred[:, 1]).astype(float)
    return dict(
        pair_accuracy=float(win.mean()),
        by_group=[float(win[groups == g].mean()) for g in range(4)],
        n_group=[int((groups == g).sum()) for g in range(4)],
        correct=[int(win[groups == g].sum()) for g in range(4)],
    )


def fit(v, y, g, mask, ridge, personal):
    # Multi-task kernel ridge on signed chosen-minus-rejected differences.
    # Standardization uses only fit users. The zero-intercept pair loss is
    # equivalent to fitting both orders of every training pair.
    mu = v[mask].mean((0, 1))
    std = v[mask].std((0, 1)).clamp_min(1e-3)
    z = ((v - mu) / std).clamp(-6, 6) / np.sqrt(v.shape[-1])
    x = (z[:, 0] - z[:, 1])[mask].double()
    group = torch.as_tensor(g[mask])
    gram = (x @ x.T) * (1 + personal * (group[:, None] == group[None, :]).double())
    targets = torch.as_tensor(0.5 + 0.5 * (y[mask, 0] - y[mask, 1]), dtype=torch.double)
    a = torch.linalg.solve(
        gram + ridge * torch.eye(len(gram), dtype=torch.double), targets
    )
    w = torch.stack(
        [(a * (1 + personal * (group == i).double())) @ x for i in range(4)]
    ).float()
    raw = (z @ w.T).numpy()
    shift = []
    scale = []
    for i in range(4):
        idx = mask & (g == i)
        # A common positive affine scale per head preserves pair order.
        slope = max(0.01, float(y[idx].std() / max(raw[idx, :, i].std(), 1e-5)))
        shift.append(float(y[idx].mean() - slope * raw[idx, :, i].mean()))
        scale.append(slope)
    return dict(
        mu=mu, std=std, w=w, shift=torch.tensor(shift), scale=torch.tensor(scale)
    )


def predict(v, head):
    z = ((v - head["mu"]) / head["std"]).clamp(-6, 6) / np.sqrt(v.shape[-1])
    return ((z @ head["w"].T) * head["scale"] + head["shift"]).numpy()


def run():
    seed(149)
    rows = data()
    hold = np.array([r["validation"] for r in rows], dtype=bool)
    inner = np.array([sid("tune", r["user"]) % 5 == 0 for r in rows]) & ~hold
    units = np.array([r["user"] for r in rows])
    assert set(units[hold]).isdisjoint(units[~hold])
    validation = read(DATA / "study.json")["judge_validation"]
    assert all(x["units"] >= 40 and x["pairs"] >= 150 for x in validation)
    y = np.array([[r["high"], r["low"]] for r in rows])
    g = np.array([r["group"] for r in rows])
    heads = []
    for rev, keys in enumerate([["q7"]]):
        v = torch.cat([features(k) for k in keys], dim=-1)
        options = []
        for ridge in (0.1, 1.0, 10.0, 100.0):
            for personal in (0.0, 0.25, 1.0):
                head = fit(v, y, g, ~hold & ~inner, ridge, personal)
                p = predict(v[inner], head)[np.arange(inner.sum()), :, g[inner]]
                dev = rank_metrics(p, g[inner])
                options.append(
                    (dev["pair_accuracy"] + np.mean(dev["by_group"]), ridge, personal)
                )
        _, ridge, personal = max(options)
        head = fit(v, y, g, ~hold, ridge, personal)
        save(folder() / f"head-{rev}.pt", head)
        p = predict(v[hold], head)[np.arange(hold.sum()), :, g[hold]]
        metrics = rank_metrics(p, g[hold])
        result = dict(
            revision=rev,
            source=SOURCE,
            unit="user" if SOURCE == "prism" else "prompt",
            n_units=[int(len(set(units[hold & (g == i)]))) for i in range(4)],
            head_sha256=sha(folder() / f"head-{rev}.pt"),
            encoders=keys,
            ridge=ridge,
            group_residual=personal,
            fit=int((~hold).sum()),
            validation=int(hold.sum()),
            fit_units=len({r["user"] for r, h in zip(rows, hold) if not h}),
            holdout_units=len({r["user"] for r, h in zip(rows, hold) if h}),
            **metrics,
        )
        assert result["n_units"] == [x["units"] for x in validation]
        result["passed"] = passes(result)
        heads.append(result)
        write(folder() / "attempts.json", heads)
        print(result, flush=True)
        if result["passed"]:
            break
    write(
        folder() / "decision.json",
        dict(attempts=heads, selected=heads[-1], passed=passes(heads[-1])),
    )
    return heads[-1]


if __name__ == "__main__":
    run()
