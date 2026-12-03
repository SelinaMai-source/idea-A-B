"""Pre-experiment provenance and incremental output under a shared deadline."""

import gzip
import hashlib
import importlib.metadata as metadata
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
from pathlib import Path
from time import monotonic, time_ns

from psr.utils import ROOT, sha256

OUT = ROOT / "results/core_v6"
CACHE = ROOT / "cache/core_v6"
CONFIG = ROOT / "configs/core_v6/protocol.json"
C = json.loads(CONFIG.read_text())


def read(name):
    return json.loads((OUT / name).read_text())


def write(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def check_time(deadline):
    if monotonic() >= deadline:
        raise TimeoutError("Total time cap reached")


def paths_for_source():
    return sorted(
        [
            *(ROOT / "src/psr/core_v6").glob("*.py"),
            *(ROOT / "src/psr/core_v5").glob("*.py"),
            *(ROOT / "configs/core_v6").glob("*.json"),
            *(ROOT / "configs/core_v5").glob("*"),
            *(ROOT / "scripts").glob("*core_v6*.sh"),
            ROOT / "uv.lock",
            ROOT / "pyproject.toml",
            ROOT / "src/psr/utils.py",
        ]
    )


def archive_source():
    sources = {str(p.relative_to(ROOT)): p.read_bytes() for p in paths_for_source()}
    hashes = {p: hashlib.sha256(blob).hexdigest() for p, blob in sources.items()}
    key = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    archive = OUT / f"provenance/source_{key}.tar.gz"
    if not archive.exists():
        content = io.BytesIO()
        with gzip.GzipFile(fileobj=content, mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tar:
                for filename, blob in sources.items():
                    entry = tarfile.TarInfo(filename)
                    entry.size = len(blob)
                    tar.addfile(entry, io.BytesIO(blob))
        archive.parent.mkdir(parents=True, exist_ok=True)
        tmp = archive.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(content.getvalue())
        tmp.replace(archive)
    return {
        "snapshot": str(archive.relative_to(ROOT)),
        "snapshot_sha256": sha256(archive),
        "source_sha256": hashes,
    }


def start_run(stage, seconds, datasets=None):
    import torch

    key = f"{stage}_{time_ns()}"
    cuda = torch.cuda.is_available()
    packs = (
        "torch",
        "numpy",
        "scipy",
        "mujoco",
        "robosuite",
        "h5py",
        "gym",
        "robomimic",
    )
    config = json.loads(CONFIG.read_text())
    inputs = {}
    for p in datasets or []:
        inputs[str(p.relative_to(ROOT))] = sha256(p)
    manifest = {
        "id": key,
        "stage": stage,
        "resource_limit_s": seconds,
        "command": [sys.executable, "-m", "psr.core_v6.cli", *sys.argv[1:]],
        "cwd": Path.cwd().name,
        "head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "config": config,
        "inputs_sha256": inputs,
        "runtime": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "packages": {p: metadata.version(p) for p in packs},
            "cuda": cuda,
            "torch_cuda_version": torch.version.cuda,
            "mps": torch.backends.mps.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if cuda else None,
        },
        **archive_source(),
    }
    write(f"provenance/{key}.json", manifest)
    return key
