"""Resume GitHub releases by range. Verify size and CRC before extracting."""

import hashlib
import os
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SIZES = {
    "json_2.1.2_tw-pddl": 36493542,
    "json_2.1.1_json": 72018818,
    "json_2.1.1_pddl": 34881784,
}


def fetch(name, size):
    version = "0.4.0" if name.endswith("tw-pddl") else "0.2.2"
    dst = Path(os.environ["LAB"]) / "src" / (name + ".zip")
    url = f"https://github.com/alfworld/alfworld/releases/download/{version}/{dst.name}"
    step = 2**21

    def piece(offset):
        length = min(step, size - offset)
        path = dst.with_suffix(f".zip.block{offset}")
        if path.exists() and path.stat().st_size == length:
            return path
        for attempt in range(6):
            opts = ["--noproxy", "*"] if attempt in (2, 4) else []
            rc = subprocess.call(
                [
                    "curl",
                    *opts,
                    "-fsSL",
                    "--connect-timeout",
                    "12",
                    "--max-time",
                    "120",
                    "--max-filesize",
                    str(length),
                    "-r",
                    f"{offset}-{offset + length - 1}",
                    url,
                    "-o",
                    path,
                ]
            )
            if rc == 0 and path.stat().st_size == length:
                return path
        raise RuntimeError(path)

    if not dst.exists():
        with ThreadPoolExecutor(6) as pool:
            blocks = list(pool.map(piece, range(0, size, step)))
        target = dst.with_suffix(".zip.join")
        with target.open("wb") as f:
            for p in blocks:
                f.write(p.read_bytes())
    else:
        target = dst
        blocks = []
    try:
        with zipfile.ZipFile(target) as z:
            if target.stat().st_size != size or z.testzip() is not None:
                raise zipfile.BadZipFile(name)
    except zipfile.BadZipFile:
        for p in blocks:
            p.unlink()
        raise
    if target != dst:
        target.replace(dst)
        for p in blocks:
            p.unlink()
    print("verified", name, hashlib.sha256(dst.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    for n, size in SIZES.items():
        fetch(n, size)
