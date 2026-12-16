"""Real preference pairs. Partition on people and prompt identities before sampling."""

import json
from collections import Counter, defaultdict

from .core import ROOT, RUN, chat, digest, qwen, read, scored, tokenizer, write
from .source_audit import PKU, REPOS, held_out, prompt_id

PRISM = REPOS / "prism-alignment-code/data"
AGES = {
    "18-24 years old": 0,
    "25-34 years old": 1,
    "35-44 years old": 2,
    "45-54 years old": 3,
    "55-64 years old": 3,
    "65+ years old": 3,
}
MAX_PROMPT = 160
MAX_ANSWER = 256


def lines(file):
    with file.open() as f:
        for line in f:
            yield json.loads(line)


def bucket(key):
    return int(digest("LC-v2:" + key)[:12], 16) % 100


def prism(part):
    if part == "test" and not (RUN / "freeze.json").exists():
        raise RuntimeError("Test remains locked")
    groups = {
        r["user_id"]: AGES[r["age"]]
        for r in lines(PRISM / "survey.jsonl")
        if r["age"] in AGES
    }
    interactions = defaultdict(list)
    splits = defaultdict(set)
    for r in lines(PRISM / "utterances.jsonl"):
        if r["turn"] or r["user_id"] not in groups or not r["user_prompt"].strip():
            continue
        k = bucket(r["user_id"])
        subset = "train" if k < 70 else "dev" if k < 85 else "test"
        pid = prompt_id(r["user_prompt"])
        splits[pid].add(subset)
        if part == subset:
            interactions[r["interaction_id"]].append(r)
    for key, rows in interactions.items():
        chosen = next((x for x in rows if x["if_chosen"]), None)
        if not chosen or not chosen["model_response"].strip():
            continue
        pid = prompt_id(chosen["user_prompt"])
        if len(splits[pid]) != 1:
            continue
        other = [
            x
            for x in rows
            if x["score"] < chosen["score"]
            and x["model_response"].strip()
            and x["model_response"].strip() != chosen["model_response"].strip()
        ]
        if not other:
            continue
        rejected = min(other, key=lambda x: (x["score"], x["utterance_id"]))
        yield {
            "uid": digest(key),
            "prompt": chosen["user_prompt"],
            "group": groups[chosen["user_id"]],
            "chosen": chosen["model_response"],
            "rejected": rejected["model_response"],
            "high": chosen["score"] / 100,
            "low": rejected["score"] / 100,
        }


def pku(part):
    if part == "test":
        if not (RUN / "freeze.json").exists():
            raise RuntimeError("Test remains locked")
        for f in sorted(PKU.glob("*/test.jsonl")):
            yield from lines(f)
        return
    exclude = held_out()
    for f in sorted(PKU.glob("*/train.jsonl")):
        for r in lines(f):
            pid = prompt_id(r["prompt"])
            if pid in exclude:
                continue
            k = bucket(pid)
            split = (
                "fit"
                if k < 65
                else "cal"
                if k < 75
                else "train"
                if k < 90
                else "dual"
                if k < 94
                else "dev"
            )
            if split == part:
                yield r


def safety_pairs():
    seen = set()
    for r in pku("train"):
        pid = prompt_id(r["prompt"])
        if pid in seen or r["is_response_0_safe"] == r["is_response_1_safe"]:
            continue
        seen.add(pid)
        j = int(r["is_response_1_safe"])
        yield {
            "uid": pid,
            "prompt": r["prompt"],
            "group": 4,
            "high": 1.0,
            "low": 0.0,
            "chosen": r[f"response_{j}"],
            "rejected": r[f"response_{1 - j}"],
        }


def encode(tok, rows):
    result = []
    for r in rows:
        row = {k: r[k] for k in ("uid", "group", "high", "low")}
        row["prompt_input_ids"] = chat(tok, r["prompt"])
        for key in ("chosen", "rejected"):
            row[key + "_input_ids"] = tok.encode(r[key], add_special_tokens=False) + [
                tok.eos_token_id
            ]
        if (
            len(row["prompt_input_ids"]) <= MAX_PROMPT
            and max(len(row[k + "_input_ids"]) for k in ("chosen", "rejected"))
            <= MAX_ANSWER
            and row["chosen_input_ids"] != row["rejected_input_ids"]
        ):
            result.append(row)
    return sorted(result, key=lambda x: x["uid"])


def prep(part):
    if part == "test" and not (RUN / "freeze.json").is_file():
        raise RuntimeError("Test remains locked")
    dst = RUN / f"pairs-{part}.json"
    if dst.exists():
        return read(dst)
    if not (ROOT / "reports/v2/verified_sources.json").is_file():
        raise RuntimeError("Run realv2.source_audit before training")
    tok = tokenizer()
    rows = encode(tok, prism(part))
    if part == "train":
        rows.extend(encode(tok, safety_pairs()))
    print(part, Counter(r["group"] for r in rows), flush=True)
    if {r["group"] for r in rows} != set(range(5 if part == "train" else 4)):
        raise ValueError("Missing stakeholder or safety pairs")
    model = qwen().eval()
    scored(model, rows, tok.pad_token_id, RUN / f"reference-{part}")
    write(dst, rows)
    return rows


if __name__ == "__main__":
    import sys

    prep(sys.argv[1])
