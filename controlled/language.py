"""Local Qwen, immutable per-batch cache. Neither labels nor remote inference endpoints enter the encoder."""

import gc
import numpy as np
from .base import CACHE, digest, sha, archive_npz, npz, check
from pathlib import Path
from embodied_shared.data import Frozen, MODEL, REV

_Q = None


def get():
    global _Q
    if _Q is None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Qwen requires exclusive CUDA in the production queue")
        _Q = Frozen()
        _Q.limit = 768
        _Q.net.config.use_cache = True
    return _Q


def release():
    global _Q
    _Q = None
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def batches(tag, items, fn, bs, unique=True):
    if unique:
        keys = list(dict.fromkeys(items))
        ids = {k: i for i, k in enumerate(keys)}
        index = np.array([ids[k] for k in items], int)
    else:
        keys = items
        index = np.arange(len(keys))
    root = CACHE / "qwen" / tag
    code = sha(Path(__file__))

    def safe(batch):
        import torch

        try:
            return np.asarray(fn(batch))
        except torch.cuda.OutOfMemoryError:
            if len(batch) < 2:
                raise
        gc.collect()
        torch.cuda.empty_cache()
        mid = len(batch) // 2
        return np.concatenate([safe(batch[:mid]), safe(batch[mid:])])

    out = []
    for i in range(0, len(keys), bs):
        batch = keys[i : i + bs]
        key = digest([REV, code, tag, batch])
        p = root / (key + ".npz")
        if not p.exists():
            data = safe(batch)
            check(
                data.shape[0] == len(batch)
                and (data.dtype.kind == "U" or np.isfinite(data).all()),
                "incomplete Qwen batch",
            )
            archive_npz(p, values=data, key=np.asarray(key))
        obj = npz(p)
        check(
            obj["key"].item() == key and len(obj["values"]) == len(batch),
            "inference cache mismatch",
        )
        out.append(obj["values"])
        if i % (bs * 40) == 0 or i + bs >= len(keys):
            print(tag, min(i + bs, len(keys)), len(keys), flush=True)
    return np.concatenate(out)[index]


def choice(tag, lines, n=2, reason=False, bs=12):
    def compute(batch):
        q = get()
        q.ids = [q.tok.encode(c, add_special_tokens=False)[0] for c in "ABCDEFGHIJK"]
        return q.encode(batch, n, reason)[1]

    return batches(tag + f"-{n}-{int(reason)}", lines, compute, bs).astype(float)


def action_ll(pairs):
    """Mean next-token log probability of the observed action, normalized by action length."""

    def compute(batch):
        import torch

        q = get()
        q.ids = [q.tok.encode(c, add_special_tokens=False)[0] for c in "ABCDEFGHIJK"]
        ids = [q.tok.encode(p, add_special_tokens=False) for p, a in batch]
        ys = [q.tok.encode(" " + a, add_special_tokens=False) for p, a in batch]
        seq = [x + y for x, y in zip(ids, ys)]
        width = max(map(len, seq))
        tokens = torch.tensor(
            [[q.tok.pad_token_id] * (width - len(x)) + x for x in seq],
            device=q.net.device,
        )
        mask = torch.tensor(
            [[0] * (width - len(x)) + [1] * len(x) for x in seq], device=q.net.device
        )
        with torch.inference_mode():
            h = q.net.model(
                input_ids=tokens, attention_mask=mask, use_cache=False, return_dict=True
            ).last_hidden_state
            z = torch.cat([a[-len(y) - 1 : -1] for a, y in zip(h, ys)])
            target = torch.tensor(sum(ys, []), device=z.device)
            lp = -torch.nn.functional.cross_entropy(
                q.net.lm_head(z).float(), target, reduction="none"
            )
            return (
                torch.stack([v.mean() for v in lp.split(list(map(len, ys)))])
                .cpu()
                .numpy()
            )

    return batches("inverse-action", pairs, compute, 8)


def visual(tag, items, render, reason=False):
    def compute(batch):
        import torch
        from transformers import AutoProcessor

        q = get()
        q.ids = [q.tok.encode(c, add_special_tokens=False)[0] for c in "ABCDEFGHIJK"]
        if not hasattr(q, "processor"):
            q.processor = AutoProcessor.from_pretrained(
                MODEL, local_files_only=True, min_pixels=56 * 56, max_pixels=336 * 336
            )
            q.processor.tokenizer.padding_side = "left"
        proc = q.processor
        text = [
            proc.apply_chat_template(
                [
                    dict(
                        role="user",
                        content=[dict(type="image"), dict(type="text", text=x[0])],
                    )
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for x in batch
        ]
        images = [render(*x[1:]) for x in batch]

        def encode(lines):
            return proc(
                text=list(lines), images=images, padding=True, return_tensors="pt"
            ).to(q.net.device)

        with torch.inference_mode():
            inp = encode(text)
            if reason:
                gen = q.net.generate(**inp, max_new_tokens=18, do_sample=False)
                rationale = q.tok.batch_decode(
                    gen[:, inp.input_ids.size(1) :], skip_special_tokens=True
                )
                inp = encode(
                    [
                        t + r + "\nFinal answer (A or B):"
                        for t, r in zip(text, rationale)
                    ]
                )
            q.net.rope_deltas = None
            scores = (
                q.net(**inp, use_cache=False, return_dict=True)
                .logits[:, -1, q.ids[:2]]
                .float()
            )
            return scores.softmax(-1).cpu().numpy()

    return batches(tag + str(int(reason)), items, compute, 3)


def rationales(lines):
    def compute(batch):
        import torch

        q = get()
        text = [
            q.tok.apply_chat_template(
                [dict(role="user", content=line)],
                tokenize=False,
                add_generation_prompt=True,
            )
            for line in batch
        ]
        inp = q.tok(text, padding=True, return_tensors="pt").to(q.net.device)
        with torch.inference_mode():
            gen = q.net.generate(**inp, max_new_tokens=36, do_sample=False)
        return np.asarray(
            q.tok.batch_decode(
                gen[:, inp.input_ids.size(1) :], skip_special_tokens=True
            )
        )

    return batches("intro-rationale", lines, compute, 8)
