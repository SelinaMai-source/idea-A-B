"""LongMemEval_M. Session RRF uses official Stella V5 and BM25 ranking caches.
An active probe is a Qwen relevance check of one candidate. The Qwen reader
and local judge use separate calls. The upstream QA grading prompts are
unchanged but the Qwen judge is a proxy, not an official leaderboard score.
Retrieval repeats are deterministic. Uncertainty in QA reflects decoding."""

import ast
import hashlib
import json
import re
from collections import defaultdict, deque
from datetime import datetime
from functools import lru_cache

import ijson
import numpy as np
import torch

from realv2.core import LAB, ROOT, chat, digest, qwen, read, tokenizer, write

FULL = "WHI-MEM-v2"
BASELINES = ("RAG-Rank", "MemoryBank", "Generative-Agents")
OPTIONAL = ()
ENDPOINTS = ("recall5", "qa")
SUBSETS = ("knowledge-update", "single-session-preference", "multi-session")
BUDGETS = (0, 0.2, 0.5, 1.0)
METRICS = {k: 1 for k in ENDPOINTS}
METRICS.update(
    {f"{g}/{b}/{k}": 1 for g in ("all", *SUBSETS) for b in BUDGETS for k in ENDPOINTS}
)
V1 = LAB.parent / "v1"
DATA = V1 / "data/longmemeval_m"
SHA = "fb5413e3b077c62927daab794836991a2fcfa61ceacab57dc679fb02daaff2d9"


def grader():
    source = V1 / "repos/LongMemEval/src/evaluation/evaluate_qa.py"
    # Extract only the official rubric function to avoid OpenAI client side effects.
    code = source.read_bytes()
    if (
        hashlib.sha256(code).hexdigest()
        != "ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251"
    ):
        raise ValueError("The official LongMemEval rubric changed")
    func = next(
        n
        for n in ast.parse(code).body
        if isinstance(n, ast.FunctionDef) and n.name == "get_anscheck_prompt"
    )
    scope = {"__builtins__": {"NotImplementedError": NotImplementedError}}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(source), "exec"), scope)  # noqa: S102 - digest-pinned function above
    return scope["get_anscheck_prompt"]


@lru_cache(2)
def signature(model):
    return read(ROOT / f"reproduction/long_{model}.json")


def rank_cache(i, entry, model):
    info = signature(model)
    if info["sha256"] != SHA:
        raise ValueError("Wrong source for retrieval")
    item = read(V1 / "artifacts/long" / info["resume_key"] / f"{i:03d}.json")
    if item["id"] != entry["question_id"]:
        raise ValueError("Wrong question order")
    rank = defaultdict(deque)
    for j, name in enumerate(item["ranking"]):
        rank[name.replace("noans", "answer")].append(j)
    ids = entry["haystack_session_ids"]
    # Official haystacks can repeat the same session ID. Preserve multiplicity.
    if len(item["ranking"]) != len(ids):
        raise ValueError("Inconsistent session count")
    return np.array([rank[s].popleft() for s in ids]), item["excluded"]


def drift(texts, ages):
    # Observed recurrences of lexical anchors in newer sessions estimate
    # persistence. A beta prior pools low-support clusters toward global retention.
    ordered = np.argsort(ages)
    stats = np.zeros((3, 2))
    seen = set()
    labels = np.zeros(len(texts), int)
    repeats = np.zeros(len(texts))
    for i in ordered:
        s = texts[i].lower()
        c = (
            0
            if re.search(r"\b(prefer|allergic|always|favorite|cannot|never)\b", s)
            else 1
            if re.search(r"\b(today|yesterday|now|recently|changed|tomorrow)\b", s)
            else 2
        )
        labels[i] = c
        tokens = set(re.findall("[a-z]{6,}", s))
        repeats[i] = len(seen & tokens) / max(1, len(tokens))
        stats[c] += [repeats[i], 1.0]
        seen.update(tokens)
    global_mean = (stats[:, 0].sum() + 1) / (stats[:, 1].sum() + 2)
    retention = (stats[:, 0] + 8 * global_mean) / (stats[:, 1] + 8)
    return -np.log(retention[labels]) / 30, repeats, labels


def priority(s, age, lam):
    # Age cost C(t)=s(1-exp(-2 lambda t)). With instantaneous reset the
    # break-even intervention price is t*C(t)-integral_0^t C(u)du.
    u = 2 * lam * age
    return s * (-np.expm1(-u) - u * np.exp(-u)) / (2 * lam)


@torch.inference_mode()
def reply(model, tok, prompt, seed, size, stochastic):
    from transformers import GenerationConfig

    ids = chat(tok, prompt)
    if len(ids) > 8192:
        raise ValueError("Reader prompt exceeds declared budget")
    x = torch.tensor([ids], device="cuda")
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed)
        cfg = GenerationConfig(
            max_new_tokens=size,
            do_sample=stochastic,
            temperature=0.7 if stochastic else 1.0,
            top_p=0.9 if stochastic else 1.0,
            top_k=0,
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
        result = model.generate(
            x, attention_mask=torch.ones_like(x), generation_config=cfg
        )
    return tok.decode(result[0, len(ids) :], skip_special_tokens=True).strip()


def one(job, i, entry, model, tok, rubric):
    qid = entry["question_id"]
    q = entry["question"]
    qtype = entry["question_type"]
    sess = entry["haystack_sessions"]
    texts = [" ".join(t["content"] for t in x if t["role"] == "user") for x in sess]

    def dt(s):
        return datetime.strptime(s[:10], "%Y/%m/%d")

    age = np.array(
        [
            max(0, (dt(entry["question_date"]) - dt(d)).days)
            for d in entry["haystack_dates"]
        ],
        float,
    )
    st, exclude = rank_cache(i, entry, "stella")
    bm, _ = rank_cache(i, entry, "bm25")
    s = 30 * (1 / (61 + st) + 1 / (61 + bm))
    lam, reinforce, _labels = drift(texts, age)
    root = job.base / job.key / "generation" / job.phase / qid

    def cached_answer(prompt, size, stochastic=False):
        seed = job.rng(qid) if stochastic else 0
        path = root / (digest(json.dumps([prompt, size, seed])) + ".json")
        if not path.exists():
            write(path, reply(model, tok, prompt, seed, size, stochastic))
        return read(path)

    def short(text, n):
        ids = tok.encode(text, add_special_tokens=False)
        return tok.decode(ids[:n] if len(ids) <= n else ids[: n // 2] + ids[-n // 2 :])

    def display(j):
        return (
            entry["haystack_dates"][j]
            + "\n"
            + short("\n".join(t["role"] + ": " + t["content"] for t in sess[j]), 920)
        )

    top = np.argsort(-s, kind="stable")[:10]
    importance = np.zeros_like(s)
    for j in top:
        result = cached_answer(
            "Rate how important this memory is to the person from 1 to 10. Reply with only a number.\n"
            + display(j),
            4,
        )
        match = re.search(r"\d+", result)
        importance[j] = np.clip(int(match[0]), 1, 10) / 10 if match else 0.5
    gold = {
        sid
        for sid, turns in zip(entry["haystack_session_ids"], sess, strict=True)
        if "answer" in sid
        and any(t.get("has_answer") for t in turns if t["role"] == "user")
    }
    out = {}
    answers = {}
    for method in [FULL, "No-Index", "Shared-Drift", *BASELINES]:
        rates = np.full_like(lam, lam.mean()) if method == "Shared-Drift" else lam
        # Revision 1 discounts hypotheses where sparse and dense retrieval
        # disagree. Revision 2 additionally bounds the influence of old outliers.
        relevance = s
        if job.rev:
            agreement = 2 * np.sqrt((st + 61.0) * (bm + 61.0)) / (st + bm + 122.0)
            relevance = s * agreement
        idx = priority(relevance, age, rates)
        weight = (0.10, 0.20, 0.05)[job.rev]
        persistent = np.exp(-rates * age)
        if method == "RAG-Rank":
            base = s
        elif method == "MemoryBank":
            base = s * np.exp(-age / (1 + 30 * reinforce))
        elif method == "Generative-Agents":
            base = (s + importance + 0.995**age) / 3
        else:
            base = s * (1 - weight + weight * persistent)
        indexed = method in (FULL, "Shared-Drift")
        if indexed:
            if job.rev == 2:
                adjustment = idx / (np.median(idx[top]) + idx + 1e-8)
            else:
                adjustment = idx / (1 + idx.max())
            base = base + weight * adjustment
        order = top[np.argsort(-(idx if indexed else base)[top], kind="stable")]
        for budget in BUDGETS:
            n = round(budget * 10)
            scores = base.copy()
            for j in order[:n]:
                probe = cached_answer(
                    "Does this session contain information useful for answering the question? Respond yes or no.\n"
                    + q
                    + "\n"
                    + display(j),
                    5,
                )
                scores[j] += 0.22 if probe.lower().startswith("yes") else -0.12
            selected = top[np.argsort(-scores[top], kind="stable")[:5]]
            ctx = "\n\n".join(display(j) for j in selected)
            answer = cached_answer(
                "Use only this dated conversation history. Respect updated preferences and facts. If evidence is missing say so. Answer briefly.\n"
                + ctx
                + "\nCurrent date "
                + entry["question_date"]
                + "\nQuestion: "
                + q,
                128,
                True,
            )
            answers[f"{method}/{budget}"] = answer
            decision = cached_answer(
                rubric(qtype, q, entry["answer"], answer, abstention="_abs" in qid), 10
            )
            hit = gold.issubset({entry["haystack_session_ids"][j] for j in selected})
            out[f"{method}/{budget}"] = {
                "qa": float("yes" in decision.lower()),
                "recall5": float(hit),
                "eligible": int(exclude is None),
                "probes": n,
            }
    return {"type": qtype, "rows": out, "question_id": qid, "answers": answers}


def run(job):
    with DATA.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Wrong LongMemEval release")
    model, tok = qwen().eval(), tokenizer()
    rubric = grader()
    rows = []
    with DATA.open("rb") as f:
        for i, entry in enumerate(ijson.items(f, "item", use_float=True)):
            dev = int(digest("long-v2-" + entry["question_id"])[:8], 16) % 5 == 0
            if dev == job.testing:
                continue
            rows.append(
                job.cached(
                    f"question-{i}",
                    lambda i=i, entry=entry: one(job, i, entry, model, tok, rubric),
                )
            )
    out = {}
    for m in [FULL, "No-Index", "Shared-Drift", *BASELINES]:
        result = {}
        for b in BUDGETS:
            path = job.folder / "hypotheses" / f"{m}-{b}.jsonl"
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(".partial")
            with tmp.open("w") as f:
                for row in rows:
                    print(
                        json.dumps(
                            {
                                "question_id": row["question_id"],
                                "hypothesis": row["answers"][f"{m}/{b}"],
                            }
                        ),
                        file=f,
                    )
            tmp.replace(path)
        for group in ("all", *SUBSETS):
            for b in BUDGETS:
                selected = [
                    r["rows"][f"{m}/{b}"]
                    for r in rows
                    if group == "all" or r["type"] == group
                ]
                eligible = [r for r in selected if r["eligible"]]
                if not eligible:
                    raise ValueError(f"No eligible questions in {group}")
                key = f"{group}/{b}/"
                result[key + "recall5"] = float(
                    np.mean([r["recall5"] for r in eligible])
                )
                result[key + "qa"] = float(np.mean([r["qa"] for r in selected]))
                result[key + "count"] = len(selected)
                result[key + "retrieval_count"] = len(eligible)
        for k in ENDPOINTS:
            result[k] = float(np.mean([result[f"all/{b}/{k}"] for b in BUDGETS]))
        out[m] = result
    return out


def gate(means, removed):
    keys = [f"all/{b}/{k}" for k in ENDPOINTS for b in BUDGETS] + [
        f"{s}/0/{k}" for s in SUBSETS[:2] for k in ENDPOINTS
    ]
    return [
        f"{m} {k}"
        for m in ("No-Index", "Shared-Drift", "RAG-Rank")
        for k in keys
        if means[FULL][k] <= means[m][k]
    ]


def question_intervals(jobs):
    """Resample paired questions after averaging common decoding seeds.
    Deterministic retrieval has no meaningful run-to-run sampling variance.
    """
    tables = []
    for job in jobs:
        rows = [read(p) for p in sorted(job.folder.glob("question-*.json"))]
        keyed = {row["question_id"]: row for row in rows}
        if len(keyed) != len(rows) or not rows:
            raise ValueError("Question panel incomplete")
        if tables and set(tables[0]) != set(keyed):
            raise ValueError("Unpaired questions")
        tables.append(keyed)
    out = {}
    for group in ("all", *SUBSETS):
        for b in BUDGETS:
            for k in ENDPOINTS:
                ids = [
                    i
                    for i, r in tables[0].items()
                    if (group == "all" or r["type"] == group)
                    and (k == "qa" or r["rows"][f"{FULL}/{b}"]["eligible"])
                ]
                rng = np.random.default_rng(2718)
                draws = rng.integers(len(ids), size=(4000, len(ids)))
                for method in (*BASELINES, "No-Index", "Shared-Drift"):
                    delta = np.mean(
                        [
                            [
                                table[i]["rows"][f"{FULL}/{b}"][k]
                                - table[i]["rows"][f"{method}/{b}"][k]
                                for i in ids
                            ]
                            for table in tables
                        ],
                        axis=0,
                    )
                    out[f"{group}/{b}/{k}/{method}"] = {
                        "n": len(ids),
                        "difference": float(delta.mean()),
                        "paired_bootstrap95": np.quantile(
                            delta[draws].mean(1), [0.025, 0.975]
                        ).tolist(),
                    }
    return out
