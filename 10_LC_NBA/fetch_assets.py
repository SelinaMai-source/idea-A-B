"""Pinned public files, restartable byte ranges, SHA verification before use."""

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from realv2.core import LAB, read, write
from realv2.fetch import valid

ROOT = LAB / "lcgp"
MODELS = {
    "beaver": (
        "PKU-Alignment/beaver-7b-v1.0-cost",
        "c1bd343d2ddc2cb810bd736563c7ad0bf38f6b28",
    ),
    "q3": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
    "deberta": (
        "microsoft/deberta-v3-small",
        "a36c739020e01763fe789b4b85e2df55d6180012",
    ),
}


def fetch(name):
    repo, rev = MODELS[name]
    meta = ROOT / "meta" / (repo.split("/")[-1] + ".json")
    meta.parent.mkdir(exist_ok=True, parents=True)
    if not meta.exists():
        tmp = meta.with_suffix(".tmp")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "5",
                f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",
                "-o",
                tmp,
            ],
            check=True,
        )
        tmp.replace(meta)
    info = read(meta)
    if info["sha"] != rev or info["id"] != repo:
        raise ValueError(repo)
    folder = ROOT / "models" / name
    folder.mkdir(parents=True, exist_ok=True)
    records = [
        r
        for r in info["siblings"]
        if r["rfilename"].endswith((".safetensors", ".bin", ".model", ".txt", ".json"))
    ]

    def do(job):
        rec, left, end, tmp = job
        size = end - left
        if tmp.is_file() and tmp.stat().st_size == size:
            return tmp
        hosts = [
            ("huggingface.co", rev, False),
            ("hf-mirror.com", rev, True),
            ("huggingface.co", "main", False),
            ("hf-mirror.com", "main", True),
        ]
        hosts.insert(0, ("www.modelscope.cn/models", "master", True))
        hosts.extend(
            [
                ("hf-mirror.com", "main", False),
                ("www.modelscope.cn/models", "master", False),
            ]
        )
        for k in range(12):
            for host, ver, direct in hosts:
                path = f"https://{host}/{repo}/resolve/{ver}/{rec['rfilename']}"
                if k % 3 == 2 and not direct:
                    path += f"?download=true&piece={left}"
                flags = ["--noproxy", "*"] if direct else []
                off = tmp.stat().st_size if tmp.exists() else 0
                t = tmp.with_suffix(".response")
                subrange = (
                    ["-r", f"{left + off}-{end - 1}"]
                    if rec["size"] != size or off
                    else []
                )
                cmd = [
                    "curl",
                    *flags,
                    "--connect-timeout",
                    "9",
                    "--max-time",
                    "90",
                    "--max-filesize",
                    str(size - off),
                    "-fsSL",
                    *subrange,
                    path,
                    "-o",
                    t,
                    "-D",
                    "-",
                ]
                t.unlink(missing_ok=True)
                res = subprocess.run(
                    cmd, check=False, capture_output=True, text=True, errors="replace"
                )
                if not t.exists() or not 0 < t.stat().st_size <= size - off:
                    continue
                if (
                    subrange
                    and f"bytes {left + off}-{end - 1}/" not in res.stdout.lower()
                ):
                    continue
                if not subrange and t.stat().st_size != size:
                    continue
                with tmp.open("ab") as f:
                    f.write(t.read_bytes())
                t.unlink()
                if tmp.stat().st_size == size:
                    return tmp
            print(name, rec["rfilename"], left, "retry", k, flush=True)
            time.sleep(3 + k * 5)
        raise RuntimeError(tmp)

    with ThreadPoolExecutor(8 if name == "beaver" else 4) as pool:
        for rec in sorted(records, key=lambda r: r["size"]):
            p = folder / rec["rfilename"]
            if valid(p, rec):
                continue
            n = rec["size"]
            step = 16 * 2**20
            parts = [
                (rec, l, min(l + step, n), folder / (p.name + f"-{l}.chunk"))
                for l in range(0, n, step)
            ]
            pieces = list(pool.map(do, parts))
            tmp = p.with_suffix(".assembling")
            with tmp.open("wb") as f:
                for part in pieces:
                    f.write(part.read_bytes())
            if not valid(tmp, rec):
                tmp.unlink()
                for part in pieces:
                    part.unlink()
                raise ValueError(f"Digest mismatch {p}")
            tmp.replace(p)
            for part in pieces:
                part.unlink()
            print("verified", p, flush=True)
    write(
        folder / "verified.json",
        {
            "repo": repo,
            "revision": rev,
            "files": {
                r["rfilename"]: r.get("lfs", {}).get("sha256", r["blobId"])
                for r in records
            },
        },
    )


if __name__ == "__main__":
    import sys

    fetch(sys.argv[1])
