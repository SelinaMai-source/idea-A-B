"""Check raw inputs and emit only provenance. No policy outputs or task scores."""

import hashlib
import json
import subprocess
from zipfile import ZipFile

from realv2.core import LAB, ROOT, read
from realv2.fetch import valid

V1 = LAB.parent / "v1"
REV = "739950a079cdaed5a44fcc662efc40244c205d06"
MELD = "e8cedf27b5d2877e198332c957127e16eb214afe"
VL = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
ARCHIVES = {
    "json_2.1.2_tw-pddl": "eea90499df27b9cb3147d1d1927264146d38194b575e25f70a82875545742dcb",
    "json_2.1.1_json": "25171f16e20ad7b048c47275c45b0babf3aa1cbab29cec97387922350a9844bc",
    "json_2.1.1_pddl": "913942ebed06659ea0da2f8122512d98bc6add30d84961ca803132d8fbcad585",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def blob(repo, rev, rel, path):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", V1 / "repos" / repo, *args], text=True
        ).strip()

    expected = git("rev-parse", rev + ":" + rel)
    if git("hash-object", "--no-filters", path) != expected:
        raise ValueError(path)
    return expected


def main():
    report = {}
    for split in ("train", "dev", "test"):
        report["meld/" + split] = blob(
            "MELD-code",
            MELD,
            f"data/MELD/{split}_sent_emo.csv",
            LAB / f"data/meld/{split}.csv",
        )
    for year in (2019, 2020):
        for split in ("train", "test"):
            rel = f"src/human_aware_rl/static/human_data/cleaned/{year}_hh_trials_{split}.pickle"
            report[f"cook/{year}/{split}"] = blob(
                "overcooked_ai", REV, rel, LAB / "src/overcooked" / rel
            )
    for name, h in ARCHIVES.items():
        file = LAB / f"src/{name}.zip"
        if sha(file) != h:
            raise ValueError(file)
        with ZipFile(file) as z:
            for info in z.infolist():
                if (
                    not info.is_dir()
                    and z.read(info)
                    != (LAB / "data/alfworld" / info.filename).read_bytes()
                ):
                    raise ValueError(info.filename)
        report[name] = h
    games = LAB / "data/alfworld/json_2.1.1"
    report["games"] = {
        p.name: len(list(p.glob("*/*/game.tw-pddl")))
        for p in sorted(games.iterdir())
        if p.is_dir()
    }
    if (
        report["games"].get("valid_unseen") != 134
        or sum(report["games"].values()) != 4027
    ):
        raise ValueError("Incomplete ALFWorld")
    print("Human records and ALFWorld verified", report["games"])
    report["longmemeval_m"] = sha(V1 / "data/longmemeval_m")
    for method in ("bm25", "stella"):
        meta = read(ROOT / f"reproduction/long_{method}.json")
        if report["longmemeval_m"] != meta["sha256"]:
            raise ValueError(method)
        cache = V1 / "artifacts/long" / meta["resume_key"]
        h = hashlib.sha256()
        for i in range(500):
            row = read(cache / f"{i:03d}.json")
            h.update(json.dumps([row["id"], row["ranking"], row["excluded"]]).encode())
        report[method] = {"key": meta["resume_key"], "rankings_sha256": h.hexdigest()}
    print("LongMemEval and 1000 ranking files verified")
    info = read(LAB / "data/Qwen2.5-VL-7B-Instruct.meta")
    if info["sha"] != VL:
        raise ValueError("Unexpected model")
    files = {r["rfilename"]: r for r in info["siblings"]}
    model = LAB / "models/qwen-vl"
    shards = set(read(model / "model.safetensors.index.json")["weight_map"].values())
    if len(shards) != 5:
        raise ValueError("Incomplete shard index")
    for name in sorted(
        shards
        | {
            "config.json",
            "chat_template.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
            "model.safetensors.index.json",
            "merges.txt",
            "vocab.json",
            "preprocessor_config.json",
        }
    ):
        rec = files[name]
        if not valid(model / name, rec):
            raise ValueError(name)
        report["qwen-vl/" + name] = (
            rec["lfs"]["sha256"] if "lfs" in rec else rec["blobId"]
        )
        print("verified", name)
    dest = ROOT / "reports/v2/panel_inputs.json"
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if dest.exists() and dest.read_text() != text:
        raise RuntimeError("Panel inputs changed")
    if not dest.exists():
        tmp = dest.with_suffix(".partial")
        tmp.write_text(text)
        tmp.replace(dest)
    print("Verified", dest)


if __name__ == "__main__":
    main()
