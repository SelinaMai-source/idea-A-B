"""MATH development and transfer inputs. Only the prompt may leave the scorer.

The original benchmark is documented at https://github.com/hendrycks/math .
This reader pins the subject-split EleutherAI mirror, including the individual
LFS hashes from https://huggingface.co/api/datasets/EleutherAI/hendrycks_math?blobs=true .
The lexical scorer follows common conventions of the authors' math_equivalence.py.
It deliberately does no symbolic evaluation and does not claim semantic equivalence.
No dataset fetch, cache read or experiment runs on import.
"""

import hashlib
import io
import json
import os
import random
import re
import urllib.request
from pathlib import Path

from .data import _atomic

REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
SOURCE = "https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/" + REVISION
FIT, CERT, ROUNDS = 24, 64, 10
METHODS = frozenset(("AFlow", "MIPROv2", "TextGrad", "ADAS", "DGM"))
TRAIN = ("algebra", "prealgebra", "number_theory")
OOD = ("counting_and_probability", "geometry")
# Subject field, rows before filtering, file bytes and SHA-256.
SHARDS = {
    ("algebra", "train"): (
        "Algebra",
        1744,
        505186,
        "73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f",
    ),
    ("prealgebra", "train"): (
        "Prealgebra",
        1205,
        383626,
        "765b526fb5c0b8385cb7be2c16bf4f6f28cf71f2bc15c826abfbb5fa7f8616cc",
    ),
    ("number_theory", "train"): (
        "Number Theory",
        869,
        308653,
        "81c08649149b39811f2d1d7ddf5dfccf6c4c8044a2e169cfb24db09160c941f4",
    ),
    ("counting_and_probability", "test"): (
        "Counting & Probability",
        474,
        175032,
        "c324818949c75a6227c0328a8499d58023cbbf6757cfc1736f5ab24cc8d87966",
    ),
    ("geometry", "test"): (
        "Geometry",
        479,
        263835,
        "98720f3a8134ad9784fd8951195245264495df03ffc5c9485a9a54ff5ae2431a",
    ),
}


def _approved_home() -> Path:
    """Refuse both network and local reads without the completed seed-17 gate."""
    denied = "MATH locked pending a complete, passing MBPP-HumanEval seed-17 net gain"
    try:
        home = Path(os.environ["CERT_HOME"])
        gate = json.loads((home / "runs/17/net_gain.json").read_text(encoding="utf-8"))
    except (KeyError, OSError, ValueError) as exc:
        raise PermissionError(denied) from exc
    names = gate.get("methods") if isinstance(gate, dict) else None
    if not (
        isinstance(names, list)
        and len(names) == len(METHODS)
        and all(isinstance(n, str) for n in names)
        and set(names) == METHODS
        and type(gate.get("seed")) is int
        and gate["seed"] == 17
        and gate.get("benchmark") == "MBPP-HumanEval"
        and gate.get("passed") is True
        and gate.get("complete") is True
    ):
        raise PermissionError(denied)
    return home


def _records(subject, split):
    home = _approved_home()
    topic, count, size, sha = SHARDS[subject, split]
    name = f"{subject}/{split}-00000-of-00001.parquet"
    path = home / "data/math" / REVISION / name
    cached = path.is_file()
    if cached:
        with path.open("rb") as f:
            raw = f.read(size + 1)
    else:
        try:
            with urllib.request.urlopen(f"{SOURCE}/{name}", timeout=35) as f:
                raw = f.read(size + 1)
        except OSError as exc:
            raise OSError(
                f"Unable to fetch pinned MATH shard. Cache it at {path}"
            ) from exc
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"MATH file size or SHA-256 mismatch for {name}")
    if not cached:
        _atomic(path, raw)
    import pyarrow.parquet as pq

    table = pq.ParquetFile(io.BytesIO(raw)).read(
        columns=["problem", "solution", "type", "level"], use_threads=False
    )
    if table.num_rows != count or table.column_names != [
        "problem",
        "solution",
        "type",
        "level",
    ]:
        raise ValueError(f"Unexpected MATH schema or row count in {name}")
    rows = table.to_pylist()
    if any(row["type"] != topic for row in rows):
        raise ValueError(f"Unexpected MATH subject in {name}")
    return rows


_MAX_OUTPUT, _MAX_ANSWER = 65536, 2048
_BOX = re.compile(r"\\(?:boxed|fbox)\b\s*")
_LABEL = re.compile(
    r"(?:^|\n)\s*(?:final answer|(?:the )?answer)\s*(?:is\b|:)\s*", re.IGNORECASE
)


def _balanced_end(text, start):
    """Find the closing brace for a braced argument, ignoring escaped braces."""
    depth = 0
    escaped = False
    for i in range(start, len(text)):
        c = text[i]
        if escaped:
            escaped = False
        elif c == "\\":
            escaped = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def extract_answer(response: str, *, reference=False) -> str:
    """Take the final box. A malformed final box cannot revive an earlier guess."""
    if not isinstance(response, str) or len(response) > _MAX_OUTPUT:
        return ""
    text = response.strip()
    boxes = list(_BOX.finditer(text))
    if boxes:
        start = boxes[-1].end()
        if text[start : start + 1] == "{":
            end = _balanced_end(text, start)
            if end is None:
                return ""
            result = text[start + 1 : end]
        elif start and text[start - 1].isspace():
            result = text[start:].split("$", 1)[0].split("\n", 1)[0]
        else:
            return ""
    else:
        labels = list(_LABEL.finditer(text))
        if labels:
            result = text[labels[-1].end() :].split("\n", 1)[0]
        elif reference or "\n" in text:
            return ""
        else:
            result = text
    return result.strip() if len(result) <= _MAX_ANSWER else ""


def normalize_answer(answer: str) -> str:
    """Bounded string rewrites for MATH-style LaTeX. Never parse executable input."""
    if not isinstance(answer, str) or len(answer) > _MAX_ANSWER:
        return ""
    a = answer.strip()
    if a.endswith("."):
        a = a[:-1].rstrip()
    for left, right in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if a.startswith(left) and a.endswith(right):
            a = a[len(left) : -len(right)].strip()
            break
    a = a.replace("\\\\", "\\")
    a = re.sub(r"\\(?:left|right)\b", "", a)
    a = re.sub(r"\\text\{\s+[^{}]*\}\s*$", "", a)
    a = re.sub(r"\\[dt]frac", lambda _: r"\frac", a)
    for token in (r"\!", r"\,", r"\$", r"\%", r"^{\circ}", r"^\circ"):
        a = a.replace(token, "")
    a = "".join(a.split())
    a = re.sub(r"^[a-zA-Z]=", "", a)
    a = re.sub(r"(?<!\d)\.(?=\d)", "0.", a)
    a = re.sub(r"\\sqrt([a-zA-Z0-9])", r"\\sqrt{\1}", a)
    a = re.sub(r"\\frac([a-zA-Z0-9])([a-zA-Z0-9])", r"\\frac{\1}{\2}", a)
    a = re.sub(r"\\frac([a-zA-Z0-9])(?=\{)", r"\\frac{\1}", a)
    a = re.sub(r"^(-?\d+)/(-?\d+)$", r"\\frac{\1}{\2}", a)
    if a == "0.5":
        return r"\frac{1}{2}"
    return a


def matches(output: str, answer: str) -> bool:
    """Compare a model's final answer with a private, already extracted target."""
    guess = normalize_answer(extract_answer(output))
    return bool(guess and guess == normalize_answer(answer))


def _task(subject, split, index, row):
    uid = f"MATH/{subject}/{split}/{index}"
    prompt = row["problem"].strip()
    answer = extract_answer(row["solution"], reference=True)
    if not prompt or not normalize_answer(answer):
        raise ValueError(f"Missing problem or unscorable reference for {uid}")
    return {"id": uid, "prompt": prompt, "answer": answer}


def load_math(seed: int, rounds: int = 10) -> list:
    """Reuse the same 24 fit tasks per seed. Each round gets 64 fresh train tasks."""
    if type(seed) is not int or type(rounds) is not int or not 1 <= rounds <= ROUNDS:
        raise ValueError("MATH requires an integer seed and 1 to 10 rounds")
    _approved_home()
    unique = {}
    for subject in TRAIN:
        for index, row in enumerate(_records(subject, "train")):
            key = " ".join(row["problem"].split())
            unique.setdefault(key, (subject, index, row))
    pool = list(unique.values())
    random.Random(seed).shuffle(pool)
    count = FIT + CERT * rounds
    if len(pool) < count:
        raise ValueError("Insufficient disjoint MATH prompts")
    tasks = [_task(s, "train", i, r) for s, i, r in pool[:count]]
    return [
        ([task.copy() for task in tasks[:FIT]], tasks[offset : offset + CERT])
        for offset in range(FIT, count, CERT)
    ]


def load_math_ood() -> list:
    """Read only Counting & Probability and Geometry test, restricted to levels 3–5."""
    _approved_home()
    result = []
    for subject in OOD:
        tasks = [
            _task(subject, "test", i, row)
            for i, row in enumerate(_records(subject, "test"))
            if row["level"] in ("Level 3", "Level 4", "Level 5")
        ]
        if not tasks:
            raise ValueError(f"No MATH OOD tasks for {subject}")
        result.extend(tasks)
    return result
