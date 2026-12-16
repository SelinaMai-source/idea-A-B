"""Check the locally cached Qwen vision model without running any predictions."""

import json
from .download import check
from .long import BASE, ROOT, save

REPO = "Qwen/Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"


def audit():
    root = BASE.parent / "models"
    meta = json.loads((root / "metadata.json").read_bytes())
    if (meta["id"], meta["sha"]) != (REPO, REVISION):
        raise ValueError("Qwen model revision changed")
    records = {}
    for rec in meta["siblings"]:
        name = rec["rfilename"]
        if name in {".gitattributes", "README.md"}:
            continue
        if "/" in name or not check(root / "qwen" / name, rec):
            raise ValueError("Changed file: " + name)
        records[name] = (
            dict(bytes=rec["size"], sha256=rec["lfs"]["sha256"])
            if "lfs" in rec
            else dict(bytes=rec["size"], git_blob=rec["blobId"])
        )
    index = json.loads((root / "qwen/model.safetensors.index.json").read_text())
    weights = set(index["weight_map"].values())
    if len(weights) != 5 or weights != {
        x for x in records if x.endswith(".safetensors")
    }:
        raise ValueError("Shards do not agree with weight map")
    save(
        ROOT / "reproduction/qwen_files.json",
        dict(model=REPO, revision=REVISION, stage="files_only", files=records),
    )


if __name__ == "__main__":
    audit()
