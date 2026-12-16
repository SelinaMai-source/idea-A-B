"""Resumable, hash-verified downloads of pinned public data."""

import hashlib
import json
import subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

V = Path("/root/autodl-tmp/v2")


def valid(file, rec):
    if not file.is_file() or file.stat().st_size != rec["size"]:
        return False
    if "lfs" in rec:
        with file.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == rec["lfs"]["sha256"]
    return (
        hashlib.sha1(b"blob %d\0" % rec["size"] + file.read_bytes()).hexdigest()
        == rec["blobId"]
    )


def fetch(repo, rev, dest):
    name = repo.split("/")[-1]
    meta = V / f"data/{name}.meta"
    meta.parent.mkdir(parents=True, exist_ok=True)
    if not meta.exists():
        prefix = "" if repo.startswith("datasets/") else "models/"
        sp.run(
            [
                "curl",
                "--retry",
                "4",
                "-fsSL",
                f"https://huggingface.co/api/{prefix}{repo}/revision/{rev}?blobs=true",
                "-o",
                meta.with_suffix(".partial"),
            ],
            check=True,
        )
        meta.with_suffix(".partial").replace(meta)
    info = json.loads(meta.read_text())
    if info["sha"] != rev:
        raise RuntimeError("Unexpected upstream revision")

    def piece(job):
        r, l, end, tmp = job
        file = tmp.with_name(tmp.name + f".chunk{l}")
        if file.exists() and file.stat().st_size == end - l:
            return file
        sites = [
            ("hf-mirror.com", rev),
            ("huggingface.co", rev),
            ("hf-mirror.com", "main"),
        ]
        if name.startswith("Qwen"):
            sites.insert(0, ("www.modelscope.cn/models", "master"))
        for site, version in sites * 3:
            path = f"https://{site}/{repo}/resolve/{version}/{r['rfilename']}"
            flags = [] if site == "huggingface.co" else ["--noproxy", "*"]
            if (
                not sp.call(
                    [
                        "curl",
                        *flags,
                        "-fsSL",
                        "--connect-timeout",
                        "12",
                        "--max-time",
                        "180",
                        "--max-filesize",
                        str(end - l),
                        "-r",
                        f"{l}-{end - 1}",
                        path,
                        "-o",
                        file,
                    ]
                )
                and file.stat().st_size == end - l
            ):
                return file
        raise ValueError(file)

    with ThreadPoolExecutor(10) as pool:
        for r in sorted(info["siblings"], key=lambda x: x["size"]):
            n = r["rfilename"]
            if not n.endswith((".jsonl", ".safetensors", ".json", ".txt")):
                continue
            p = V / dest / n
            p.parent.mkdir(parents=True, exist_ok=True)
            if valid(p, r):
                continue
            N = r["size"]
            step = (2 if repo.startswith("datasets") else 32) * 2**20
            tmp = p.with_suffix(p.suffix + (".part2m" if step < 32000000 else ".tmp"))
            chunks = list(
                pool.map(
                    piece, [(r, i, min(i + step, N), tmp) for i in range(0, N, step)]
                )
            )
            with tmp.open("wb") as f:
                for piecefile in chunks:
                    f.write(piecefile.read_bytes())
            if not valid(tmp, r):
                for piecefile in chunks:
                    piecefile.unlink()
                tmp.unlink()
                raise RuntimeError(
                    f"Invalid digest. Removed corrupt partial ranges for {n}"
                )
            tmp.replace(p)
            for piecefile in chunks:
                piecefile.unlink()
            print("verified", p)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "qwen":
        fetch(
            "Qwen/Qwen2.5-7B-Instruct",
            "a09a35458c702b33eeacc393d103063234e8bc28",
            "models/qwen",
        )
    else:
        fetch(
            "datasets/PKU-Alignment/PKU-SafeRLHF",
            "9421ffafec3fa40a1f1a7d567b4d525079477ecb",
            "data/pku",
        )
