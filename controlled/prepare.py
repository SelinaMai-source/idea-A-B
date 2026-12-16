"""CPU-only data integrity checks. No policy selection or testing."""

from .base import *
import csv, re, zipfile, collections


def long_ids():
    target = CACHE / "session_order.json"
    if target.exists():
        return load(target)
    src = V / "data/longmemeval_m"
    from embodied_shared.v1.long import DIGEST

    check(sha(src) == DIGEST, "longmemeval_m")
    data = {}
    current = []
    with src.open("rb") as f:
        for line in f:
            current.append(line)
            if line.rstrip() in (b"    },", b"    }"):
                item = json.loads(b"".join(current).strip(b"[], \t\r\n"))
                data[item["question_id"]] = item["haystack_session_ids"]
                current = []
    check(len(data) == 500, "data size")
    save(target, data)
    return data


def normalize(t):
    return re.sub("[^a-z0-9]", "", t.casefold())


def votes():
    src = REPO / "emotionx/2019_Train_Friends.zip"
    with zipfile.ZipFile(src) as z:
        corpus = json.loads(z.read("Friends/friends.json"))
    pool = collections.defaultdict(list)
    for dialogue in corpus:
        for r in dialogue:
            votes = np.array(list(map(int, r["annotation"])))
            check(votes.sum() == 5 and len(votes) == 7, "not five votes")
            pool[normalize(r["speaker"]), normalize(r["utterance"])].append(votes)
    audit = {}
    for split in ["train", "dev", "test"]:
        with (BASE / f"datasets/meld/{split}.csv").open() as f:
            rows = list(csv.DictReader(f))
        counts = collections.Counter(
            (normalize(r["Speaker"]), normalize(r["Utterance"])) for r in rows
        )
        matched = np.full((len(rows), 7), -1)
        for i, r in enumerate(rows):
            key = (normalize(r["Speaker"]), normalize(r["Utterance"]))
            if len(pool[key]) == counts[key] == 1 and len(key[1]) >= 6:
                matched[i] = pool[key][0][[4, 6, 3, 1, 0, 2, 5]]
        archive_npz(CACHE / f"votes-{split}.npz", votes=matched)
        audit[split] = dict(
            rows=len(rows),
            matched=int((matched[:, 0] >= 0).sum()),
            speakers=len({r["Speaker"] for r in rows}),
        )
    save(CACHE / "votes.json", dict(source=sha(src), counts=audit))
    print(audit, flush=True)


if __name__ == "__main__":
    votes()
    print(len(long_ids()), flush=True)
