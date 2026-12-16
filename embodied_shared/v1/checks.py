"""Input checks and environment smoke tests. These do not score a method."""

from collections import Counter
import csv
import json
import math
import sys

from .long import BASE, ROOT, save, sha


def jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def check_mm():
    root = BASE / "repos/MMToM-QA"
    paths = [
        root / name
        for name in [
            "Benchmark/questions.json",
            "files/multimodal_representations.json",
            "files/closeness.json",
            "files/inference_raw.json",
        ]
    ]
    q, rep, raw = (jsonl(paths[i]) for i in (0, 1, 3))
    assert len(q) == len(rep) == len(raw) == 600
    keys = ["episode", "start_time", "end_time", "question_type", "answer"]
    # The pinned parser has a malformed prompt. Read its replacement list as data.
    import ast

    parser = (root / "BIP-ALM/text_parsing.py").read_text()
    try:
        ast.parse(parser)
        failure = None
    except SyntaxError as exc:
        failure = dict(line=exc.lineno, error=exc.msg)
    rules = ast.literal_eval(
        parser.split("replacements = ", 1)[1].split("for old, new", 1)[0].strip()
    )

    def replace_words(text):
        for old, new in rules:
            text = text.replace(old, new)
        return text

    aligned = sum(all(a[k] == b[k] for k in keys) for a, b in zip(q, rep))
    raw_counts = {k: sum(a[k] == b[k] for a, b in zip(q, raw)) for k in keys}
    normalized = sum(
        replace_words(a["question"]) == b["question"] for a, b in zip(q, rep)
    )
    return dict(
        questions=len(q),
        episodes=len({x["episode"] for x in q}),
        representation_alignment=aligned,
        fields=keys,
        parser_error=failure,
        raw_matches=raw_counts,
        normalized_matches=normalized,
        exact_text_matches=sum(a["question"] == b["question"] for a, b in zip(q, rep)),
        by_type=Counter(str(x["question_type"]) for x in q),
        files={p.name: sha(p) for p in paths},
    )


def check_cook():
    sys.path.insert(0, str(BASE / "repos/overcooked_ai/src"))
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, Action

    results = {}
    for name in (
        "cramped_room",
        "asymmetric_advantages",
        "coordination_ring",
        "counter_circuit",
        "forced_coordination",
    ):
        mdp = OvercookedGridworld.from_layout_name(name)
        state = mdp.get_standard_start_state()
        for a in Action.ALL_ACTIONS:
            for b in Action.ALL_ACTIONS:
                nxt, info = mdp.get_state_transition(state, (a, b))
                if len(nxt.players) != 2 or not all(
                    map(math.isfinite, info["sparse_reward_by_agent"])
                ):
                    raise ValueError(name)
        results[name] = len(Action.ALL_ACTIONS) ** 2
    return dict(
        start_state_action_pairs=results,
        example_metadata={
            m: sha(BASE / "source" / (m + ".params")) for m in ("COLE", "MEP", "FCP")
        },
    )


def check_memorybank():
    result = {}
    for language in ("en", "cn"):
        file = (
            BASE
            / f"repos/MemoryBank-SiliconFriend-code/eval_data/{language}/probing_questions_{language}.jsonl"
        )
        result[language] = dict(
            sha256=sha(file),
            probes=sum(len(v) for r in jsonl(file) for v in r.values()),
        )
    return result


def check_dialfred():
    file = BASE / "repos/DialFRED-code/data/dialfred_human_qa.csv"
    with file.open() as f:
        items = list(csv.DictReader(f))
    keys = {}
    for r in items:
        keys.setdefault((r["task"], r["trial"]), set()).add(r["split"])
    return dict(
        sha256=sha(file),
        split=Counter(r["split"] for r in items),
        overlapping_trials=sum(len(s) > 1 for s in keys.values()),
    )


def check_crema():
    file = BASE / "repos/CREMA-D-code/processedResults/tabulatedVotes.csv"
    with file.open() as f:
        rows = list(csv.DictReader(f))
    entropy = []
    for row in rows:
        counts = [int(row[k]) for k in "ADFHNS"]
        total = sum(counts)
        if total != int(row["numResponses"]) or not total:
            raise ValueError(row["fileName"])
        entropy.append(-sum(x / total * math.log2(x / total) for x in counts if x))
    return dict(
        sha256=sha(file),
        votes_rows=len(rows),
        clips=len({r["fileName"] for r in rows}),
        actors=len({r["fileName"].split("_")[0] for r in rows}),
        mean_entropy_bits=sum(entropy) / len(entropy),
    )


def check_prism():
    root = BASE / "repos/prism-alignment-code/data"

    def rows(name):
        with (root / (name + ".jsonl")).open() as f:
            for line in f:
                yield json.loads(line)

    ids = [r["user_id"] for r in rows("survey")]
    users = set(ids)
    conversations = {}
    for row in rows("conversations"):
        key = row["conversation_id"]
        if key in conversations:
            raise ValueError("Duplicate conversation id")
        conversations[key] = row["user_id"]
    utterances = set()
    scores = Counter()
    per_user = Counter()
    foreign_keys = 0
    for row in rows("utterances"):
        key = row["utterance_id"]
        if key in utterances:
            raise ValueError("Duplicate utterance id")
        utterances.add(key)
        per_user[row["user_id"]] += 1
        scores[row["score"]] += 1
        foreign_keys += int(conversations.get(row["conversation_id"]) != row["user_id"])
    return dict(
        files={
            key: sha(root / (key + ".jsonl"))
            for key in ["survey", "conversations", "utterances"]
        },
        survey_rows=len(ids),
        unique_survey_users=len(users),
        conversations=len(conversations),
        conversation_users=len(set(conversations.values())),
        utterance_users=len(per_user),
        utterances=len(utterances),
        unlinked_conversations=sum(uid not in users for uid in conversations.values()),
        unlinked_utterances=foreign_keys,
        score_histogram={str(k): v for k, v in scores.items()},
        user_response_count_histogram={
            str(n): v for n, v in sorted(Counter(per_user.values()).items())
        },
    )


def collect():
    checks = {}
    for name, function in [
        ("02", check_mm),
        ("04", check_cook),
        ("06", check_memorybank),
        ("07", check_dialfred),
        ("10", check_prism),
        ("09", check_crema),
    ]:
        checks[name] = function()
        print(name, checks[name])
    save(ROOT / "reproduction/checks.json", checks)


if __name__ == "__main__":
    collect()
