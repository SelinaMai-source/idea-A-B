"""Acquire pinned official LIBERO code and demonstration files."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from psr.utils import sha256

from .common import C, CONFIG, UPSTREAMS
from .robot import DATA, LIBERO


def expected_data_hashes():
    return json.loads(CONFIG.with_name("libero_data_sha256.json").read_text())


def fetch_data(item):
    name, check = item
    target = DATA / name
    if target.exists():
        if (target.stat().st_size, sha256(target)) != (check["bytes"], check["sha256"]):
            raise ValueError(f"Existing file does not match the upstream pin: {target}")
        return
    part = target.with_suffix(".hdf5.part")
    revision = C["libero_data_revision"]
    url = f"https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/{revision}/libero_goal/{name}"
    subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--continue-at",
            "-",
            "--retry",
            "2",
            "--max-time",
            "600",
            "--silent",
            "--show-error",
            "--output",
            str(part),
            url,
        ],
        check=True,
    )
    if (part.stat().st_size, sha256(part)) != (check["bytes"], check["sha256"]):
        raise ValueError(f"Downloaded size or SHA-256 mismatch: {part}")
    part.replace(target)


def prepare():
    remote = UPSTREAMS["libero"]
    LIBERO.parent.mkdir(parents=True, exist_ok=True)
    if not LIBERO.exists():
        LIBERO.mkdir()
        subprocess.run(["git", "init", "-q", str(LIBERO)], check=True)
    checkout = subprocess.run(
        ["git", "-C", str(LIBERO), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    if checkout.returncode:
        subprocess.run(
            [
                "git",
                "-C",
                str(LIBERO),
                "fetch",
                "--depth=1",
                remote["url"],
                remote["revision"],
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(LIBERO), "checkout", "--detach", "FETCH_HEAD"], check=True
        )
    elif checkout.stdout.strip() != remote["revision"]:
        raise ValueError(f"Existing source folder has a different revision: {LIBERO}")
    DATA.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(fetch_data, expected_data_hashes().items()))
