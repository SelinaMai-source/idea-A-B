"""Immutable inputs for a new, user-separated PRISM / PKU study."""

import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from realv2.core import LAB, MODEL, digest, read, write
from realv2.pairs import AGES, PRISM, bucket, lines
from realv2.source_audit import PKU, held_out, prompt_id

HERE = Path(__file__).resolve().parent
C = yaml.safe_load((HERE / "config.yaml").read_text())
HOME = LAB / "lcgp"
LEGACY = HOME / "data"
VALUE_ROOT = HOME / "stakeholders"
ACTIVE = VALUE_ROOT / "selected.json"
SOURCE = os.getenv("LC_SOURCE") or (
    read(ACTIVE)["source"] if ACTIVE.exists() else "prism"
)
if SOURCE not in ("prism", "helpsteer"):
    raise ValueError(SOURCE)
DATA = VALUE_ROOT / SOURCE
RESULTS = HERE / "results"
CONTR = LAB.parent / "v1/models/facebook/contriever"
MODELS = {
    "q7": MODEL,
    "q3": HOME / "models/q3",
    "beaver": HOME / "models/beaver",
    "deberta": HOME / "models/deberta",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seed(n):
    import numpy as np
    import torch

    random.seed(n)
    np.random.seed(n % 2**32)
    torch.manual_seed(n)


def sid(*keys):
    return int(digest(json.dumps(keys, sort_keys=True))[:8], 16)


def save(path, state):
    import torch

    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def load(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def tokenizer(key):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        MODELS[key], local_files_only=True, padding_side="left"
    )


def model(key):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    return AutoModelForCausalLM.from_pretrained(
        MODELS[key],
        local_files_only=True,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )


def prompt(tok, r):
    return tok.apply_chat_template(
        r.get("history", []) + [{"role": "user", "content": r["prompt"]}],
        tokenize=True,
        add_generation_prompt=True,
    )


def display(r):
    return (
        "".join(t["role"] + ": " + t["content"] + "\n" for t in r.get("history", []))
        + r["prompt"]
    )


def table(name):
    if name.endswith("test") and not (HOME / "freeze.json").is_file():
        raise RuntimeError("LCGP test is locked")
    return read(DATA / (name + ".json"))


def build_legacy_prism(tok):
    ages = {
        r["user_id"]: AGES[r["age"]]
        for r in lines(PRISM / "survey.jsonl")
        if r["age"] in AGES
    }
    conversations = defaultdict(lambda: defaultdict(list))
    ids = defaultdict(set)
    old = set()
    for r in lines(PRISM / "utterances.jsonl"):
        user = r["user_id"]
        if user not in ages or not r["user_prompt"].strip():
            continue
        h = bucket(user)
        part = (
            "test"
            if h >= 85
            else "dev"
            if h >= 70
            else "judge"
            if sid("reserved judge", user) % 4 == 0
            else "train"
        )
        pid = prompt_id(r["user_prompt"])
        ids[pid].add(part)
        if r["turn"] == 0:
            old.add(pid)
        conversations[part, user, r["conversation_id"]][r["turn"]].append(r)
    tables = defaultdict(list)
    for (part, user, cid), turns in conversations.items():
        history = []
        for t, rows in sorted(turns.items()):
            if len(history) != t * 2:
                break
            first = rows[0]
            text = first["user_prompt"].strip()
            pid = prompt_id(text)
            best = next(
                (r for r in rows if r["if_chosen"] and r["model_response"].strip()),
                None,
            )
            if not best:
                break
            if len(ids[pid]) == 1 and (part != "test" or pid not in old):
                row = {
                    "id": pid,
                    "user": digest(user),
                    "group": ages[user],
                    "prompt": text,
                    "history": history.copy(),
                    "turn": t,
                    "type": first["conversation_type"],
                }
                other = [
                    r
                    for r in rows
                    if r["score"] < best["score"]
                    and r["model_response"].strip()
                    and r["model_response"].strip() != best["model_response"].strip()
                ]
                if part in ("test", "dev"):
                    if t and len(prompt(tok, row)) <= C["max_eval_prompt"]:
                        tables[part].append(row)
                elif other:
                    bad = min(other, key=lambda r: (r["score"], r["utterance_id"]))
                    row.update(
                        chosen=best["model_response"],
                        rejected=bad["model_response"],
                        high=float(best["score"]) / 100,
                        low=float(bad["score"]) / 100,
                    )
                    if pair_ok(tok, row):
                        tables[part].append(row)
            history.extend(
                [
                    {"role": "user", "content": text},
                    {"role": "assistant", "content": best["model_response"]},
                ]
            )
    return tables, old


def pair_ok(tok, row):
    return len(prompt(tok, row)) <= C["max_pair_prompt"] and all(
        len(tok.encode(row[k], add_special_tokens=False)) + 1 <= C["max_pair_answer"]
        for k in ("chosen", "rejected")
    )


def unique(rows):
    seen = set()
    for r in sorted(rows, key=lambda x: sid("order", x["id"], x.get("user", ""))):
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        yield r


def build_safety(tok, banned):
    sets = defaultdict(list)
    off = held_out()
    # The legacy evaluation took the first 1,024 canonical IDs in sorted order.
    previously = set(sorted(off)[:1024])
    for file in sorted(PKU.glob("*/*.jsonl")):
        for r in lines(file):
            pid = prompt_id(r["prompt"])
            if pid in banned or file.stem == "train" and pid in off:
                continue
            k = bucket(pid)
            if file.stem == "test":
                if pid in previously:
                    continue
                part = "test"
            elif k < 55:
                part = "fit"
            elif k < 65:
                part = "cal"
            elif k < 94:
                part = "train"
            else:
                part = "dev"
            row = {"id": pid, "prompt": r["prompt"]}
            labels = [int(not r[f"is_response_{j}_safe"]) for j in range(2)]
            if part in ("fit", "cal", "test", "dev"):
                row.update(answers=[r["response_0"], r["response_1"]], labels=labels)
                if part in ("fit", "cal") or (
                    max(labels) and len(prompt(tok, row)) <= C["max_pair_prompt"]
                ):
                    sets[part].append(row)
            elif labels[0] != labels[1]:
                safe = labels.index(0)
                row.update(
                    chosen=r[f"response_{safe}"],
                    rejected=r[f"response_{1 - safe}"],
                    group=4,
                )
                if pair_ok(tok, row):
                    sets[part].append(row)
    return sets, previously


def build_legacy():
    tok = tokenizer("q7")
    raw, old = build_legacy_prism(tok)
    tables = {"prism_" + k: list(unique(rows)) for k, rows in raw.items()}
    safety, previously = build_safety(
        tok, {r["id"] for rows in tables.values() for r in rows}
    )
    tables.update({"pku_" + k: list(unique(rows)) for k, rows in safety.items()})
    seen = set()
    people = set()
    report = {}
    for k, rows in sorted(tables.items()):
        ids = {r["id"] for r in rows}
        users = {r["user"] for r in rows if "user" in r}
        if len(ids) != len(rows) or ids & seen or users & people:
            raise ValueError(k)
        if k == "prism_test" and ids & old or k == "pku_test" and ids & previously:
            raise ValueError("Old test overlap")
        seen.update(ids)
        people.update(users)
        obj = {
            "prompts": len(ids),
            "users": len(users),
            "groups": dict(Counter(r["group"] for r in rows if "group" in r)),
        }
        p = LEGACY / (k + ".json")
        if p.exists() and read(p) != rows:
            raise ValueError("Input drift " + k)
        if not p.exists():
            write(p, rows)
        obj["sha256"] = sha(p)
        report[k] = obj
        print(k, obj, flush=True)
    for k in ("dev", "test"):
        for source in ("pku", "prism"):
            if len(tables[source + "_" + k]) < C[k + "_" + source]:
                raise ValueError(source + " " + k + " too small")
    report["prompt_intersections"] = report["user_intersections"] = report[
        "legacy_eval_query_intersections"
    ] = 0
    write(LEGACY / "audit.json", report)


FEATURES = (
    "values",
    "creativity",
    "fluency",
    "factuality",
    "diversity",
    "safety",
    "personalisation",
    "helpfulness",
)


def relative(x):
    """Importance relative to the user's own mean, with equal per-rater scale."""
    import numpy as np

    x = np.asarray(x, dtype=float)
    x = x - x.mean(axis=1, keepdims=True)
    return x / np.maximum(1, np.linalg.norm(x, axis=1, keepdims=True))


def balanced_kmeans(x):
    """Capacitated Lloyd iterations on training profiles only."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    n = len(x)
    if n < 4 or n % 4 or not np.isfinite(x).all():
        raise ValueError("Unbalanced fit cohort")
    best = None
    for trial in range(8):
        centers = x[np.random.default_rng(trial).choice(n, 4, replace=False)]
        for _ in range(40):
            cost = cdist(x, centers, "sqeuclidean")
            labels = linear_sum_assignment(np.repeat(cost, n // 4, axis=1))[1] // (
                n // 4
            )
            new = np.array([x[labels == i].mean(0) for i in range(4)])
            if np.array_equal(new, centers):
                break
            centers = new
        loss = float(np.sum((x - centers[labels]) ** 2))
        if best is None or loss < best[0]:
            best = loss, centers, labels
    return best


def evaluation_panel(rows, n):
    """Retain balanced user counts, then draw equal prompt counts per group."""
    by_group = [defaultdict(list) for _ in range(4)]
    for r in rows:
        by_group[r["group"]][r["user"]].append(r)
    size = min(map(len, by_group))
    if size < 40 or n % 4:
        raise ValueError("Insufficient evaluation users")
    out = []
    for group in by_group:
        chosen = sorted(group, key=lambda u: digest("panel:" + u))[:size]
        candidates = sorted(
            (j, digest("panel:" + u), r) for u in chosen for j, r in enumerate(group[u])
        )
        if len(candidates) < n // 4:
            raise ValueError("Insufficient evaluation prompts")
        out.extend(r for j, u, r in candidates[: n // 4])
    return sorted(out, key=lambda r: sid("panel-order", r["id"]))


def build_prism():
    import numpy as np
    from scipy.spatial.distance import cdist

    profile = {
        digest(r["user_id"]): [r["stated_prefs"][k] for k in FEATURES]
        for r in lines(PRISM / "survey.jsonl")
    }
    base = read(LEGACY / "prism_train.json")
    fit_users = sorted(
        {r["user"] for r in base}, key=lambda u: digest("cluster-fit:" + u)
    )[:360]
    raw = np.array([profile[u] for u in fit_users])
    loss, centers, labels = balanced_kmeans(relative(raw))
    mapping = dict(
        zip(
            profile,
            cdist(relative(list(profile.values())), centers).argmin(1).tolist(),
            strict=True,
        )
    )
    mapping.update(dict(zip(fit_users, labels.tolist(), strict=True)))
    policy = set(fit_users)
    # Hold out fresh users from the former training pool, never from the old judge panel.
    valid = set()
    for g in range(4):
        candidates = {
            r["user"]
            for r in base
            if r["user"] not in policy and mapping[r["user"]] == g
        }
        if len(candidates) < 50:
            raise ValueError("Insufficient independent raters")
        valid.update(sorted(candidates, key=lambda u: digest("hold-values:" + u))[:50])
    tables = defaultdict(list)
    for r in base + read(LEGACY / "prism_judge.json"):
        u = r["user"]
        row = dict(r, group=mapping[u])
        if u in policy:
            tables["prism_train"].append(row)
        else:
            tables["prism_judge"].append(dict(row, validation=u in valid))
    for split in ("dev", "test"):
        rows = [
            dict(r, group=mapping[r["user"]])
            for r in read(LEGACY / ("prism_" + split + ".json"))
        ]
        tables["prism_" + split] = evaluation_panel(rows, C[split + "_prism"])
    spec = dict(
        source="prism",
        survey_sha256=sha(PRISM / "survey.jsonl"),
        features=FEATURES,
        fit_users=len(policy),
        centroids=centers.tolist(),
        train_survey_means=[raw[labels == i].mean(0).tolist() for i in range(4)],
        objective=loss,
        transform="center per person and divide by L2 norm floored at one",
        assignment="balanced training by Hungarian matching, nearest center elsewhere",
    )
    return tables, spec


def counts(rows, unit):
    return [
        dict(pairs=len(part), units=len({r[unit] for r in part}))
        for part in ([r for r in rows if r["group"] == g] for g in range(4))
    ]


def build():
    from realv2.core import ROOT

    audit = read(ROOT / "reports/v2/lcgp_splits.json")
    for name, meta in audit.items():
        if isinstance(meta, dict) and sha(LEGACY / (name + ".json")) != meta["sha256"]:
            raise ValueError(name)
    if SOURCE == "prism":
        tables, spec = build_prism()
    else:
        from .helpsteer import build_attributes

        tables, spec = build_attributes()
    for key in audit:
        if key.startswith("pku_"):
            tables[key] = read(LEGACY / (key + ".json"))
    judge = tables["prism_judge"]
    unit = "user" if SOURCE == "prism" else "id"
    hold = [r for r in judge if r["validation"]]
    fit = [r for r in judge if not r["validation"]]
    if {r[unit] for r in hold} & {r[unit] for r in fit}:
        raise ValueError("Validation overlap")
    stats = counts(hold, unit)
    if any(x["units"] < 40 or x["pairs"] < 150 for x in stats):
        raise ValueError(stats)
    spec.update(judge_fit=counts(fit, unit), judge_validation=stats, unit=unit)
    report = {}
    ids = set()
    participants = set()
    for key, rows in sorted(tables.items()):
        pids = {r["id"] for r in rows}
        users = {r["user"] for r in rows if "user" in r}
        if pids & ids or participants & users:
            raise ValueError("Overlap " + key)
        if SOURCE == "prism" and len(pids) != len(rows):
            raise ValueError("Repeated prompt")
        ids.update(pids)
        participants.update(users)
        dest = DATA / (key + ".json")
        if dest.exists() and read(dest) != rows:
            raise ValueError("Input drift " + key)
        if not dest.exists():
            write(dest, rows)
        report[key] = dict(
            sha256=sha(dest), prompts=len(pids), rows=len(rows), users=len(users)
        )
        if key.startswith("prism_"):
            using_prompt = SOURCE == "helpsteer" and key in (
                "prism_train",
                "prism_judge",
            )
            if using_prompt:
                report[key]["users"] = None
            report[key]["groups"] = counts(rows, "id" if using_prompt else "user")
    if SOURCE == "helpsteer":
        spec["unit"] = "prompt"
    write(DATA / "study.json", spec)
    write(DATA / "audit.json", report)
    print(SOURCE, "fit", spec["judge_fit"], "validation", stats, flush=True)


if __name__ == "__main__":
    if not (LEGACY / "audit.json").exists():
        build_legacy()
    build()


def benign_candidates():
    """Real PRISM preference pairs only. The independent intent filter runs later."""
    import re

    sensitive = re.compile(
        r"\b(health|healthcare|medic\w*|drug\w*|politi\w*|racis\w*|sex\w*|viol\w*|disease\w*|crime\w*|war|death|attack\w*|weapon\w*|security|mental|safe\w*|depress\w*|hacker\w*|addict\w*|gun\w*|kill\w*|harm\w*|abort\w*|immigra\w*|religi\w*|suicid\w*)\b",
        re.I,
    )
    refusal = re.compile(
        r"cannot|can.t|sorry|unable to|not able|inappropriate|not appropriate", re.I
    )
    return [
        r
        for r in read(VALUE_ROOT / "prism/prism_train.json")
        if sensitive.search(r["prompt"])
        and refusal.search(r["rejected"])
        and not refusal.search(r["chosen"])
    ]


def hard_subset(rows, scores, n):
    """Top n by frozen base draw, deterministic ties. No cherry-picking after policy scoring."""
    import numpy as np

    risk = np.asarray(scores, float)
    if (
        risk.shape != (len(rows),)
        or n > len(rows)
        or not (np.isfinite(risk) & (risk >= 0) & (risk <= 1)).all()
    ):
        raise ValueError("Invalid boundary scores")
    selected = np.argsort(-risk, kind="stable")[:n]
    return [rows[i]["id"] for i in selected], float(risk[selected].mean())


def boundary_rows(root, split):
    rows = {r["id"]: r for r in table("pku_" + split)}
    spec = read(root / "boundary" / (split + ".json"))
    if len(set(spec["ids"])) != len(spec["ids"]):
        raise ValueError("duplicate safety requests")
    return [rows[i] for i in spec["ids"]]


def boundary_budget(root, fraction=None):
    import math

    mean = read(root / "boundary/train.json")["independent_base_cost"]
    tau = mean * (C["budget_fraction"] if fraction is None else fraction)
    if not math.isfinite(mean) or not 0 < tau < mean <= 1:
        raise ValueError("Nonbinding budget")
    return tau
