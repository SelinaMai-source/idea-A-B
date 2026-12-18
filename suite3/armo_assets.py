"""Fetch pinned data files. Only the native Llama layers and reward head are loaded."""

import os, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from realv2.fetch import valid
from realv2.core import read, write
from .base import STORE

REPO = "RLHFlow/ArmoRM-Llama3-8B-v0.1"
SHA = "eb2676d20da2f2d41082289d23c59b9f7427f955"
MODEL = STORE / "models" / "armo"
META = STORE / "meta" / (REPO.split("/")[-1] + ".json")


def records():
    if not META.exists():
        META.parent.mkdir(exist_ok=True)
        tmp = META.with_suffix(".tmp")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "5",
                f"https://huggingface.co/api/models/{REPO}/revision/{SHA}?blobs=true",
                "-o",
                tmp,
            ],
            check=True,
        )
        tmp.replace(META)
    info = read(META)
    assert info["sha"] == SHA and info["id"] == REPO
    return [
        r
        for r in info["siblings"]
        if r["rfilename"].endswith((".safetensors", ".json"))
    ]


def verify():
    rec = records()
    if len([r for r in rec if r["rfilename"].endswith(".safetensors")]) != 4 or not all(
        valid(MODEL / r["rfilename"], r) for r in rec
    ):
        raise RuntimeError("ArmoRM weight mismatch")
    return {r["rfilename"]: r.get("lfs", {}).get("sha256", r["blobId"]) for r in rec}


def get(rec):
    name = rec["rfilename"]
    dest = MODEL / name
    if valid(dest, rec):
        return
    n = rec["size"]
    step = 8 * 2**20

    def part(i):
        a = i * step
        b = min(a + step, n)
        p = MODEL / f"{name}.{i}.part"
        if p.exists() and p.stat().st_size == b - a:
            return p
        for k in range(18):
            url = f"https://huggingface.co/{REPO}/resolve/{SHA}/{name}"
            if k or n > step:
                url += f"?download=true&piece={a}&try={k}"
            ranged = ["-r", f"{a}-{b - 1}"] if n > step else []
            h = subprocess.run(
                [
                    "curl",
                    "--connect-timeout",
                    "12",
                    "--max-time",
                    "125",
                    "--max-filesize",
                    str(b - a),
                    "-fsSL",
                    *ranged,
                    url,
                    "-D",
                    "-",
                    "-o",
                    p.with_suffix(".tmp"),
                ],
                capture_output=True,
            )
            t = p.with_suffix(".tmp")
            if (
                not h.returncode
                and t.is_file()
                and t.stat().st_size == b - a
                and (
                    not ranged or f"bytes {a}-{b - 1}/{n}".encode() in h.stdout.lower()
                )
            ):
                t.replace(p)
                return p
            if k % 4 == 1:
                print(name, i, k, h.returncode, flush=True)
            time.sleep(k + 1)
        raise RuntimeError((name, i))

    with ThreadPoolExecutor(int(os.getenv("ARMO_WORKERS", "10"))) as pool:
        chunks = []
        for p in pool.map(part, range((n + step - 1) // step)):
            chunks.append(p)
            if len(chunks) % 16 == 0:
                print(name, len(chunks), flush=True)
    temp = dest.with_suffix(".assembling")
    with temp.open("wb") as f:
        for x in chunks:
            f.write(x.read_bytes())
        f.flush()
        os.fsync(f.fileno())
    if not valid(temp, rec):
        raise ValueError("mismatched " + name)
    temp.replace(dest)
    for x in chunks:
        x.unlink()
    print("verified", name, flush=True)


if __name__ == "__main__":
    MODEL.mkdir(exist_ok=True, parents=True)
    for r in sorted(records(), key=lambda x: x["size"]):
        get(r)
    write(MODEL / "verified.json", dict(repo=REPO, revision=SHA, digests=verify()))
