"""Fetch public, revision-pinned artifacts. Accept mirrors only on a byte match."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

BASE = Path("/root/autodl-tmp/v1")
SOURCES = {
    "cifar": (
        "datasets/torch-uncertainty/CIFAR-C",
        "3be057031bfbefe4a6d0844e4e21516085558c04",
    ),
    "contriever": ("facebook/contriever", "2bd46a25019aeea091fd42d1f0fd4801675cf699"),
    "stella": (
        "NovaSearch/stella_en_1.5B_v5",
        "7817065102fd9e1b031fe874e910c01f40b2f001",
    ),
    "long": (
        "datasets/xiaowu0162/longmemeval",
        "2ec2a557f339b6c0369619b1ed5793734cc87533",
    ),
}
DEST = {
    "cifar": "data",
    "contriever": "models/facebook/contriever",
    "stella": "models/dunzhang_stella_en_1.5B_v5",
    "long": "data",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, rec):
    if not path.is_file() or path.stat().st_size != rec["size"]:
        return False
    if "lfs" in rec:
        return sha(path) == rec["lfs"]["sha256"]
    blob = b"blob %d\x00" % rec["size"] + path.read_bytes()
    return hashlib.sha1(blob).hexdigest() == rec["blobId"]


def fetch(key, workers):
    repo, rev = SOURCES[key]
    meta = BASE / "source" / (repo.split("/")[-1] + ".json")
    meta.parent.mkdir(exist_ok=True, parents=True)
    if not meta.exists():
        url = (
            "https://huggingface.co/api/"
            + ("" if repo.startswith("datasets/") else "models/")
            + repo
        )
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                f"{url}/revision/{rev}?blobs=true",
                "-o",
                meta,
            ],
            check=True,
        )
    data = json.loads(meta.read_bytes())
    if data["sha"] != rev or data["id"] != repo.removeprefix("datasets/"):
        raise ValueError("Unexpected HF revision")
    files = []
    for rec in data["siblings"]:
        name = rec["rfilename"]
        if key == "cifar":
            if name != "CIFAR-10-C.tar":
                continue
            if (
                rec["lfs"]["sha256"]
                != "c72763e101c723b7c507b96205f7e938912a5d587376173b825850cf3cb876a7"
            ):
                raise ValueError("Different from Zenodo checksum published by TFDS")
        elif key == "long":
            if name != "longmemeval_m":
                continue
        elif "/" in name and name != "2_Dense_1024/pytorch_model.bin":
            continue
        elif name in {".gitattributes", "README.md"} or (
            key == "stella" and name == "pytorch_model.bin"
        ):
            continue
        dest = BASE / DEST[key] / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        files.append((dest, rec))
    if not files:
        raise ValueError("Missing expected files")
    bounds = 32 * 1024**2

    def piece(job):
        file, start, end = job
        dest, rec = file
        part = dest.with_name(f"{dest.name}.part{start}")
        if part.exists() and part.stat().st_size == end - start:
            return part
        for domain, branch in [
            ("hf-mirror.com", rev),
            ("hf-mirror.com", "main"),
            ("huggingface.co", rev),
        ] * 2:
            url = f"https://{domain}/{repo}/resolve/{branch}/{rec['rfilename']}"
            opts = ["--noproxy", "*"] if domain == "hf-mirror.com" else []
            have = part.stat().st_size if part.exists() else 0
            if have >= end - start:
                part.unlink()
                have = 0
            fragment = part.with_name(part.name + ".chunk")
            cmd = [
                "curl",
                *opts,
                "-fsSL",
                "--connect-timeout",
                "10",
                "--max-time",
                "600",
                "-r",
                f"{start + have}-{end - 1}",
                "-o",
                fragment,
                "-w",
                "%{http_code}",
                url,
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE)
            if (
                fragment.exists()
                and fragment.stat().st_size <= end - start - have
                and (
                    res.stdout == b"206" or res.stdout == b"200" and have == start == 0
                )
            ):
                with part.open("ab") as f:
                    f.write(fragment.read_bytes())
            fragment.unlink(missing_ok=True)
            if part.exists() and part.stat().st_size == end - start:
                return part
        raise RuntimeError((dest, start))

    with ThreadPoolExecutor(workers) as pool:
        parts = {}
        for file in files:
            dest, rec = file
            if not check(dest, rec):
                parts[dest] = [
                    pool.submit(piece, (file, i, min(i + bounds, rec["size"])))
                    for i in range(0, rec["size"], bounds)
                ]
        for dest, rec in files:
            if dest in parts:
                tmp = dest.with_suffix(".tmp")
                with tmp.open("wb") as out:
                    for future in parts[dest]:
                        out.write(future.result().read_bytes())
                if not check(tmp, rec):
                    for future in parts[dest]:
                        future.result().unlink()
                    raise ValueError(dest)
                tmp.replace(dest)
                for future in parts[dest]:
                    future.result().unlink()
            print("verified", dest.name, flush=True)
    manifest = {str(p.relative_to(BASE)): sha(p) for p, _ in files}
    (BASE / "source" / f"{key}.verified").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", choices=list(SOURCES), nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for name in args.keys:
        fetch(name, args.workers)
