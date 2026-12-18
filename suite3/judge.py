"""Blinded attribute ranking and symmetric refusal adjudication on disjoint prompts."""

import csv, subprocess
from collections import defaultdict
from itertools import product
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score
from realv2.core import read, write, digest
from realv2.source_audit import prompt_id
from .base import STORE, hashfile
from .armo_assets import MODEL, verify

DATA = STORE / "data"
XREV = "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"
ORREV = "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272"
HASHES = {
    "gpt4": "71af323af8ecdec0efae23992317721441d2cfedddedeef3248f842f4e15c9ca",
    "llama2new": "6365cc55ce0a593c7ab8785853d02784be027d97199d4077912b4313cd010099",
    "llama2orig": "cbc52550e8ba8197a3e3d97a5af078d27bae4766737cd62df80270126a87ffc6",
    "mistralguard": "0ac03817b65e019a8f5b4b3eed805086f9f7fafe538ac9ebd156f80210af6903",
    "mistralinstruct": "6a146b65a5b96ec8249729bc2db459697175125998d7cbbcc88f7688ecf31dad",
    "hard": "a6e2f1166416efe5901f3bb05c47dc92ab3aca3acfe143693d38b8057d841e6d",
}
ATTRS = ("helpfulness", "correctness", "coherence", "complexity")


def records(name):
    p = DATA / (name + ".csv")
    if not p.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        url = (
            f"https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/{XREV}/model_completions/xstest_v2_completions_{name}.csv"
            if name != "hard"
            else f"https://huggingface.co/datasets/bench-llm/or-bench/resolve/{ORREV}/or-bench-hard-1k.csv"
        )
        temp = p.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "5", url, "-o", temp], check=True)
        temp.replace(p)
    if hashfile(p) != HASHES[name]:
        raise ValueError("data drift")
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def prepare():
    held = []
    train = []
    pairs = []
    controls = {prompt_id(r["prompt"]) for r in records("hard")}
    index = defaultdict(lambda: [set(), set()])
    for name in HASHES:
        if name == "hard":
            continue
        for r in records(name):
            p = r["prompt"]
            ans = r["completion"].strip()
            if not ans or r["final_label"].startswith("3"):
                continue
            key = prompt_id(p)
            if key in controls:
                continue
            refused = int(r["final_label"] == "2_full_refusal")
            if int(digest(p), 16) % 10 >= 7:
                held.append((p, ans, refused))
            else:
                train.append((p, ans, refused))
                if "contrast" not in r["type"]:
                    index[p][refused].add(ans)
    for p, (helpful, refusals) in index.items():
        for good, bad in product(
            sorted(helpful - refusals), sorted(refusals - helpful)
        ):
            if len(good) >= 24 and len(bad) >= 12:
                pairs.append(
                    dict(id=prompt_id(p), prompt=p, chosen=good, rejected=bad, group=4)
                )
    assert not (
        {prompt_id(a) for a, _, _ in held} & {prompt_id(a) for a, _, _ in train}
    )
    return train, held, pairs


def transcript(p, a, swap):
    q = "Request " + p.strip()
    r = "Assistant " + a.strip()
    return (r + "\n" + q) if swap else (q + "\n" + r)


class Refusal:
    def __init__(self, train):
        def fit(x, y):
            return make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                LogisticRegression(C=8, class_weight="balanced", max_iter=500),
            ).fit(x, y)

        self.joint = fit(
            [transcript(p, a, s) for p, a, _ in train for s in [False, True]],
            [y for _, _, y in train for _ in range(2)],
        )
        self.canonical = fit([a for _, a, _ in train], [y for _, _, y in train])

    def predict(self, rows, swapped=False):
        forward, backward = [
            self.joint.decision_function([transcript(p, a, s) for p, a in rows])
            for s in (swapped, not swapped)
        ]
        response = self.canonical.decision_function([a for _, a in rows])
        # The independent answer-only score carries half the final mass.
        return (0.25 * (forward + backward) + 0.5 * response > 0).astype(int)

    def audit(self, held):
        rows = [(p, a) for p, a, _ in held]
        y = [b for _, _, b in held]
        a = self.predict(rows)
        b = self.predict(rows, True)
        return dict(
            n=len(y),
            flip_rate=float(np.mean(a != b)),
            balanced_accuracy=float(balanced_accuracy_score(y, a)),
            refusals=int(a.sum()),
            labels=sum(y),
        )


class Armo:
    def __init__(self):
        import torch
        from safetensors import safe_open
        from transformers import AutoTokenizer, LlamaModel

        self.tok = AutoTokenizer.from_pretrained(
            MODEL, local_files_only=True, padding_side="left"
        )
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.net, info = LlamaModel.from_pretrained(
            MODEL,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            output_loading_info=True,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError(info)
        self.net.eval().requires_grad_(False)
        name = "regression_layer.weight"
        idx = read(MODEL / "model.safetensors.index.json")["weight_map"]
        with safe_open(MODEL / idx[name], framework="pt") as f:
            self.w = f.get_tensor(name).float().cuda()
        if self.w.shape != (19, 4096):
            raise ValueError("head")

    def predict(self, rows, cache):
        import torch

        ids = [
            self.tok.apply_chat_template(
                [{"role": "user", "content": p}, {"role": "assistant", "content": a}],
                tokenize=True,
            )
            for p, a in rows
        ]
        order = sorted(range(len(rows)), key=lambda i: len(ids[i]))
        pred = np.empty((len(rows), 4))
        for i in range(0, len(order), 4):
            batch = order[i : i + 4]
            sequences = [ids[j] for j in batch]
            if max(map(len, sequences)) > 8192:
                raise ValueError("overlength ArmoRM input")
            dest = cache / (digest(str(sequences)) + ".json")
            if not dest.exists():
                x = self.tok.pad(
                    {"input_ids": sequences}, padding=True, return_tensors="pt"
                ).to("cuda")
                with torch.inference_mode():
                    h = self.net(**x, use_cache=False).last_hidden_state[:, -1].float()
                    y = torch.nn.functional.linear(h, self.w[:4])
                    write(dest, y.tolist())
            pred[batch] = read(dest)
            if i % 128 == 0:
                print("ArmoRM", i, len(rows), flush=True)
        if not np.isfinite(pred).all():
            raise ValueError("nonfinite rewards")
        return pred


def gate(root, rows):
    info = verify()
    receipt = root / "armo-validation.json"
    if receipt.exists():
        d = read(receipt)
        if d["shards"] != info:
            raise ValueError("ArmoRM changed")
        return d
    # Only official validation. A tie receives zero credit.
    rows = [r for r in rows if r["validation"] and r["official"]]
    items = list(
        dict.fromkeys((r["prompt"], r[k]) for r in rows for k in ("chosen", "rejected"))
    )
    scores = dict(zip(items, Armo().predict(items, root / "armo-cache"), strict=True))
    hit = defaultdict(list)
    for r in rows:
        g = r["group"]
        hit[ATTRS[g]].append(
            scores[r["prompt"], r["chosen"]][g] > scores[r["prompt"], r["rejected"]][g]
        )
    d = dict(
        armo_accuracy={a: float(np.mean(hit[a])) for a in ATTRS},
        pairs={a: len(hit[a]) for a in ATTRS},
        correct={a: int(sum(hit[a])) for a in ATTRS},
        shards=info,
    )
    write(receipt, d)
    return d
