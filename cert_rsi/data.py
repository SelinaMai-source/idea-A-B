"""Checksum-pinned MBPP and HumanEval inputs. Parse trusted metadata without execution.

The MBPP test partition is search data here. HumanEval is the transfer benchmark.
Only the prompt field may be sent to a generator. The tests field is private.
"""

import ast
import gzip
import hashlib
import json
import os
import random
import re
import tempfile
import time
import urllib.error
import urllib.request
import warnings
from pathlib import Path

DATA = Path(
    os.getenv("CERT_DATA_DIR", Path(__file__).resolve().parents[2] / "cert_run/data")
)
MBPP = "mbpp.jsonl"
HUMANEVAL = "HumanEval.jsonl.gz"
SOURCES = {
    MBPP: {
        "url": "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl",
        "sha256": "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f",
    },
    HUMANEVAL: {
        "url": "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz",
        "sha256": "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
    },
}

FIT = 24
CERT = 64
ROUNDS = 10
RANGES = {
    "train": range(601, 975),
    "validation": range(511, 601),
    "test": range(11, 511),
    "all": range(11, 975),
}


def _atomic(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _check(name, raw):
    if hashlib.sha256(raw).hexdigest() != SOURCES[name]["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return raw


def cache():
    """Only this explicit setup step may use the network. Fail on cache drift."""
    for name, meta in SOURCES.items():
        path = DATA / name
        if path.exists():
            _check(name, path.read_bytes())
            continue
        for attempt in range(4):
            try:
                with urllib.request.urlopen(meta["url"], timeout=35) as response:
                    payload = response.read(2**21)
                break
            except (OSError, urllib.error.URLError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        _atomic(path, _check(name, payload))


def _records(name):
    raw = _check(name, (DATA / name).read_bytes())
    if name == HUMANEVAL:
        raw = gzip.decompress(raw)
    rows = [json.loads(line) for line in raw.splitlines()]
    ids = {r["task_id"] for r in rows}
    expected = (
        set(range(1, 975)) if name == MBPP else {f"HumanEval/{i}" for i in range(164)}
    )
    if ids != expected or len(ids) != len(rows):
        raise ValueError(f"unexpected task IDs in {name}")
    return rows


def _parse(source):
    with warnings.catch_warnings():
        # Several original regex strings have legacy Python escapes.
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source)


def _mbpp(r, challenge=False):
    setup = r["test_setup_code"]
    cases = [*r["test_list"]]
    if challenge:
        cases.extend(r["challenge_test_list"])
    tests = "\n".join([setup, *cases]).strip() + "\n"
    test_ast = _parse(tests)
    called = {
        n.func.id
        for n in ast.walk(test_ast)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    tree = _parse(r["code"])
    # Some solutions have helpers. Select the definition actually invoked by assertions.
    matches = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in called
    ]
    if len(matches) != 1:
        raise ValueError(f"ambiguous entry point {r['task_id']}")
    fn = matches[0]
    signature = f"def {fn.name}({ast.unparse(fn.args)}):"
    context = ""
    if setup:
        # The two binary-tree tasks also require this public node interface.
        context = "\nDefine Node(data) with data, left and right attributes."
    item = {
        "id": f"MBPP/{r['task_id']}",
        "entry_point": fn.name,
        "prompt": f"{r['text'].strip()}{context}\nUse this Python function signature:\n{signature}\n",
        "tests": tests,
    }
    fingerprints = (
        "".join(re.findall("[a-z0-9]+", r["text"].casefold())),
        hashlib.sha256(ast.dump(tree).encode()).hexdigest(),
        hashlib.sha256(ast.dump(test_ast).encode()).hexdigest(),
    )
    return item, fingerprints


def load_mbpp(part="train", *, challenge=False):
    """Return the original partition with public function signatures, no solutions."""
    ids = RANGES[part]
    return [_mbpp(r, challenge)[0] for r in _records(MBPP) if r["task_id"] in ids]


def load_humaneval():
    """Preserve official prompts. Keep the invocation strictly in the test field."""
    rows = []
    for raw in _records(HUMANEVAL):
        entry = raw["entry_point"]
        if not entry.isidentifier():
            raise ValueError("invalid entry point")
        tests = raw["test"] + f"\n\ncheck({entry})\n"
        _parse(tests)
        rows.append(
            {
                "id": raw["task_id"],
                "prompt": raw["prompt"],
                "tests": tests,
                "entry_point": entry,
            }
        )
    return rows


def _pool():
    # Prefer training rows over the other two partitions when resolving duplicates.
    rows = {r["task_id"]: r for r in _records(MBPP)}
    seen = [set() for _ in range(3)]
    train, extra = [], []
    for part in ("train", "validation", "test"):
        for task_id in RANGES[part]:
            item, keys = _mbpp(rows[task_id])
            if any(k in table for k, table in zip(keys, seen, strict=True)):
                continue
            for k, table in zip(keys, seen, strict=True):
                table.add(k)
            (train if part == "train" else extra).append(item)
    return train, extra


def split_mbpp(seed: int, rounds: int):
    """Fixed 24 train questions per seed, followed by fresh 64-item blocks.

    Calling with fewer rounds yields an exact prefix of the same search.
    The first ten few-shot questions and the transfer data are excluded.
    """
    if not 1 <= rounds <= ROUNDS:
        raise ValueError("rounds must be between 1 and 10")
    train, extra = _pool()
    rng = random.Random(seed)
    rng.shuffle(train)
    fit = train[:FIT]
    rest = train[FIT:] + extra
    if len(fit) != FIT or len(rest) < ROUNDS * CERT:
        raise ValueError("not enough distinct MBPP tasks")
    rng.shuffle(rest)
    return [
        ([r.copy() for r in fit], rest[i * CERT : (i + 1) * CERT])
        for i in range(rounds)
    ]


FIT_HASHES = {
    17: "c49c2f9f61a02ed0b43bbb747f1ff7b4f85da3cb21576abba72394d53ab1634d",
    42: "415352aa1deaab3cd0f1ba267976b7642211fbd1934758d046c65e12a556be3f",
    123: "e40039cb863a496abcc8c4d904b02a85d709773a5934302dfa9eff7839d7d6a2",
    2026: "2000a6b9ab50cafd78a42c9bf522fa56bf6f7220bc95d22931abe40272ec200a",
}
FIT_SEEDS = tuple(FIT_HASHES)


def _fit_payload(seed, train):
    pool = train.copy()
    random.Random(seed).shuffle(pool)
    rows = pool[:FIT]
    return json.dumps(
        {"seed": seed, "source_sha256": SOURCES[MBPP]["sha256"], "rows": rows},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()


def _fit_path(seed):
    return DATA / "fit" / f"{seed}.json"


def load_fit(seed: int):
    """Read one authenticated fit shard. No other task files are opened."""
    if seed not in FIT_SEEDS:
        raise ValueError("unknown fit seed")
    payload = _fit_path(seed).read_bytes()
    if hashlib.sha256(payload).hexdigest() != FIT_HASHES[seed]:
        raise ValueError("unexpected fit shard digest")
    return json.loads(payload)["rows"]


def main():
    cache()
    train, extra = _pool()
    for seed in FIT_SEEDS:
        payload = _fit_payload(seed, train)
        if hashlib.sha256(payload).hexdigest() != FIT_HASHES[seed]:
            raise ValueError("fit preprocessing changed")
        _atomic(_fit_path(seed), payload)
    manifest = {
        "fit_shards": FIT_HASHES,
        "sources": SOURCES,
        "mbpp_split_source": "https://github.com/google-research/google-research/blob/master/mbpp/README.md",
        "mbpp_raw_counts": {k: len(v) for k, v in RANGES.items()},
        "deduplicated_train": len(train),
        "deduplicated_search_pool": len(train) + len(extra),
        "excluded_few_shot": [1, 10],
        "deduplication": ["alphanumeric task text", "solution AST", "test AST"],
        "fit": FIT,
        "cert_per_round": CERT,
        "rounds": ROUNDS,
        "human_eval": len(load_humaneval()),
        "challenge_tests": False,
    }
    raw = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    _atomic(DATA / "manifest.json", raw.encode())
    print(raw, end="")


if __name__ == "__main__":
    main()
