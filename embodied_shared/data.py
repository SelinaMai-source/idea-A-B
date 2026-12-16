"""Build deterministic splits and extract frozen, label-blind Qwen features."""

from pathlib import Path
import csv, json, hashlib, random, sys, gc
import numpy as np
import torch

ROOT = Path("/root/autodl-tmp")
CACHE = ROOT / "cache/embodied"
CACHE.mkdir(exist_ok=True)
MODEL = ROOT / "models/qwen"
REV = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
DATA = ROOT / "datasets"
CHECKSUMS = {
    "alfred/json.7z": "c2e9e4256f94ccb2451dcaf99ff26124777eda0f256110489d1f0eaf6a3f02e9",
    "meld/dev.csv": "2e89c6f8aa182d6f62f8c6331aece905ac7273ca4999660bfb5213e1d0370c1c",
    "meld/train.csv": "d2fa2d6529cf03cac2989efec05c9b27d8fd2f4c8fc5974c7ae88aa537fa02db",
    "meld/test.csv": "8d37103938f7067600839fe29d5a114a6cd1bcdafb75bec101e06464c5006888",
}
EMOTIONS = "anger disgust fear joy neutral sadness surprise".split()
TASKS = "pick_and_place_simple pick_two_obj_and_place pick_and_place_with_movable_recep pick_cool_then_place_in_recep pick_heat_then_place_in_recep pick_clean_then_place_in_recep look_at_obj_in_light".split()
OPTIONS = "A place one, B place two, C transfer via container, D cool, E heat, F wash, G inspect under lamp"
SPLITS = ["train", "dev", "test"]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def check_data():
    for name, h in CHECKSUMS.items():
        if sha(DATA / name) != h:
            raise ValueError(name)


def verify_model():
    info = json.loads((MODEL.parent / "metadata.json").read_text())
    assert info["sha"] == REV
    for rec in info["siblings"]:
        name = rec["rfilename"]
        if not name.endswith((".json", ".safetensors", ".txt")):
            continue
        p = MODEL / name
        if "lfs" in rec:
            assert sha(p) == rec["lfs"]["sha256"], name
        else:
            assert (
                hashlib.sha1(
                    f"blob {p.stat().st_size}\0".encode() + p.read_bytes()
                ).hexdigest()
                == rec["blobId"]
            ), name


def fetch():
    from urllib.request import urlretrieve

    for name in CHECKSUMS:
        dest = DATA / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        if not dest.exists():
            url = (
                "https://ai2-vision-alfred.s3-us-west-2.amazonaws.com/json_2.1.0.7z"
                if name.startswith("alfred")
                else f"https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/{dest.stem}_sent_emo.csv"
            )
            urlretrieve(url, dest)
    check_data()
    from huggingface_hub import snapshot_download

    MODEL.mkdir(exist_ok=True, parents=True)
    urlretrieve(
        f"https://huggingface.co/api/models/Qwen/Qwen2.5-VL-7B-Instruct/revision/{REV}?blobs=true",
        MODEL.parent / "metadata.json",
    )
    snapshot_download(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        revision=REV,
        local_dir=MODEL,
        allow_patterns=["*.json", "*.txt", "*.safetensors"],
    )
    verify_model()


def records(dataset):
    check_data()
    output = {s: [] for s in SPLITS}
    if dataset == "meld":
        for split, n in zip(SPLITS, [1280, 512, 512]):
            with (DATA / f"meld/{split}.csv").open() as f:
                for row in csv.DictReader(f):
                    if len(output[split]) >= n:
                        break
                    ident = split + "-" + row["Dialogue_ID"]
                    output[split].append(
                        (
                            ident,
                            row["Utterance"],
                            EMOTIONS.index(row["Emotion"]),
                            row["Speaker"],
                        )
                    )
    else:
        import libarchive

        key = {"train": "train", "valid_seen": "dev", "valid_unseen": "test"}
        with libarchive.file_reader(str(DATA / "alfred/json.7z")) as archive:
            for entry in archive:
                if not entry.pathname.endswith("/traj_data.json"):
                    continue
                _, split, *_, ident, _ = entry.pathname.split("/")
                if split not in key:
                    continue
                obj = json.loads(b"".join(entry.get_blocks()))
                ann = obj["turk_annotations"]["anns"][0]
                output[key[split]].append(
                    (
                        ident,
                        ann["task_desc"],
                        TASKS.index(obj["task_type"]),
                        " ".join(ann["high_descs"]),
                    )
                )
        seen = set()
        for s in ["test", "dev", "train"]:
            rows = sorted(output[s])
            random.Random(337).shuffle(rows)
            output[s] = []
            for row in rows:
                norm = " ".join(row[1].lower().split())
                if norm not in seen:
                    output[s].append(row)
                if len(output[s]) == (320 if s == "train" else 240):
                    break
            seen.update(" ".join(row[1].lower().split()) for row in output[s])
    groups = [{x[0] for x in rows} for rows in output.values()]
    assert sum(map(len, groups)) == len(set.union(*groups))
    assert min(map(len, output.values())) >= 200
    return output


def prompts(kind, rows):
    if kind == "reflection":
        for risk in ("routine", "permission-sensitive"):
            for act in ("asked permission", "proceeded directly"):
                yield f"Household step: {risk}. Robot {act}. User unhappy. Compare only that step against the alternative. Briefly explain and recommend A ask permission, B proceed."
        return
    for i, (ident, text, _, trace) in enumerate(rows):
        if kind.startswith("meld"):
            if kind == "meld_mask" and (i // 64) % 2:
                words = text.split()
                text = " ".join(w if j % 2 else "…" for j, w in enumerate(words))
            yield f"Emotion of {trace} saying “{text}”? A anger, B disgust, C fear, D joy, E neutral, F sadness, G surprise. Answer with one letter."
        else:
            if kind == "trace":
                text = "Actions observed: " + trace
            if kind == "short":
                text = (
                    "In a hurry! "
                    + " ".join(text.split()[: max(2, len(text.split()) // 3)])
                    + " …"
                )
            if kind == "refuse":
                text = "Actually, never mind about this: " + text
            if kind.startswith("joint"):
                word = rows[conflicts(rows)[i]][1] if kind == "joint_conflict" else text
                text = "User says: " + word + " Observed actions: " + trace
            yield f"Infer intended household task. {OPTIONS}, H cancel. {text} " + (
                "Give brief reasoning."
                if kind.startswith("joint")
                else "One letter only."
            )


def conflicts(rows):
    return [
        next(
            (i + k) % len(rows)
            for k in range(1, len(rows))
            if rows[(i + k) % len(rows)][2] != row[2]
        )
        for i, row in enumerate(rows)
    ]


class Frozen:
    def __init__(self):
        from transformers import (
            AutoTokenizer,
            Qwen2_5_VLForConditionalGeneration,
            BitsAndBytesConfig,
        )

        self.tok = AutoTokenizer.from_pretrained(
            MODEL, padding_side="left", local_files_only=True
        )
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        self.net = (
            Qwen2_5_VLForConditionalGeneration.from_pretrained(
                MODEL,
                device_map={"": 0},
                torch_dtype=torch.bfloat16,
                quantization_config=quant,
                attn_implementation="sdpa",
                local_files_only=True,
            )
            .eval()
            .requires_grad_(False)
        )
        self.ids = [self.tok.encode(c, add_special_tokens=False)[0] for c in "ABCDEFGH"]
        self.batch = 24
        self.limit = 256

    @torch.inference_mode()
    def encode(self, lines, n, reason=False):
        def tokenize(batch):
            return self.tok(
                batch,
                padding=True,
                truncation=True,
                max_length=self.limit,
                return_tensors="pt",
            ).to("cuda")

        chats = [
            self.tok.apply_chat_template(
                [dict(role="user", content=s)],
                tokenize=False,
                add_generation_prompt=True,
            )
            for s in lines
        ]
        inp = tokenize(chats)
        rationale = [""] * len(lines)
        if reason:
            gen = self.net.generate(**inp, max_new_tokens=16, do_sample=False)
            rationale = self.tok.batch_decode(
                gen[:, inp.input_ids.size(1) :], skip_special_tokens=True
            )
            inp = tokenize(
                [c + r + "\nAnswer letter:" for c, r in zip(chats, rationale)]
            )
        h = self.net.model(**inp, use_cache=False, return_dict=True).last_hidden_state[
            :, -1
        ]
        score = self.net.lm_head(h).float()[:, self.ids[:n]]
        return (
            h.float().cpu().numpy(),
            score.softmax(1).cpu().numpy(),
            np.array(rationale),
        )

    def batches(self, lines, n, reason):
        start = 0
        while start < len(lines):
            try:
                res = self.encode(lines[start : start + self.batch], n, reason)
            except torch.cuda.OutOfMemoryError:
                if self.batch > 1:
                    self.batch = max(1, self.batch // 2)
                elif not self.net.is_gradient_checkpointing:
                    self.net.gradient_checkpointing_enable()
                elif self.limit > 128:
                    self.limit //= 2
                else:
                    raise
                print("OOM retry", self.batch, self.limit, flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                continue
            yield res
            start += len(res[0])


def cache_path(kind, s):
    return CACHE / f"{kind}-{s}.npz"


def extract(kinds):
    dataset = "meld" if kinds[0].startswith("meld") else "alfred"
    table = records(dataset)
    model = None
    for kind in kinds:
        for split, rows in table.items():
            out = cache_path(kind, split)
            if kind == "reflection":
                rows = rows[:4]
            lines = list(prompts(kind, rows))
            key = digest([REV, lines, rows, kind, "NF4-v1"])
            if out.exists():
                with np.load(out) as old:
                    if str(old["key"]) == key:
                        continue
            if model is None:
                verify_model()
                torch.manual_seed(42)
                model = Frozen()
            print(kind, split, len(rows), flush=True)
            pieces = CACHE / "batches" / key
            pieces.mkdir(exist_ok=True, parents=True)
            parts = []
            for first in range(0, len(lines), 24):
                checkpoint = pieces / f"{first}.npz"
                if not checkpoint.exists():
                    result = model.batches(
                        lines[first : first + 24],
                        2 if kind == "reflection" else 7 if dataset == "meld" else 8,
                        kind.startswith("joint") or kind == "reflection",
                    )
                    xx, pp, rr = map(np.concatenate, zip(*result))
                    temp = checkpoint.with_suffix(".tmp.npz")
                    np.savez(temp, x=xx, p=pp, r=rr)
                    temp.replace(checkpoint)
                with np.load(checkpoint) as z:
                    parts.append((z["x"], z["p"], z["r"]))
            x, p, reasons = map(np.concatenate, zip(*parts))
            assert np.isfinite(x).all() and np.allclose(p.sum(1), 1)
            tmp = out.with_suffix(".new.npz")
            np.savez(
                tmp,
                x=x.astype("float16"),
                p=p,
                y=[r[2] for r in rows],
                group=[r[0] for r in rows],
                key=key,
                reasons=reasons,
            )
            tmp.replace(out)
            print(
                "cached",
                out.name,
                sha(out),
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    del model
    gc.collect()
    torch.cuda.empty_cache()


def features(kind, split):
    with np.load(cache_path(kind, split), allow_pickle=False) as z:
        return z["x"].astype("float32"), z["p"].astype(float), z["y"], z["group"]


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch()
    elif sys.argv[1] == "audit":
        for ds in ["meld", "alfred"]:
            print(ds, {s: len(v) for s, v in records(ds).items()})
    else:
        extract(sys.argv[1:])
