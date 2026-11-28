import hashlib
import json
import subprocess
import random
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def json_write(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def append(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, allow_nan=False) + "\n")


def commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def rng_state():
    return dict(
        torch=torch.get_rng_state(),
        numpy=np.random.get_state(),
        python=random.getstate(),
        cuda=torch.cuda.get_rng_state(0) if torch.cuda.is_available() else None,
    )


def set_rng(s):
    torch.set_rng_state(s["torch"].cpu())
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])
    if s["cuda"] is not None:
        torch.cuda.set_rng_state(s["cuda"].cpu(), device=0)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def model_hash(model):
    """Fingerprint all parameters and persistent buffers, with names and types."""
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        array = value.detach().cpu().contiguous().numpy()
        h.update(repr((name, array.shape, array.dtype.str)).encode())
        h.update(array.tobytes())
    return h.hexdigest()
