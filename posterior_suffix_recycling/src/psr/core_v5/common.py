import hashlib
import json
from pathlib import Path

from psr.utils import ROOT, sha256

ROOT_CODE = Path(__file__).parent
CONFIG = ROOT / "configs/core_v5/protocol.json"
C = json.loads(CONFIG.read_text())
UPSTREAMS = json.loads(CONFIG.with_name("upstreams.json").read_text())
OUT = ROOT / "results/core_v5"
CACHE = ROOT / "cache/core_v5"
CKPT = ROOT / "checkpoints/core_v5"
REPORT = ROOT / "reports/core_v5"


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def write(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read(name):
    return json.loads((OUT / name).read_text())


def source():
    paths = sorted(ROOT_CODE.glob("*.py")) + [
        *sorted(CONFIG.parent.glob("*")),
        ROOT / "uv.lock",
        *sorted((ROOT / "scripts").glob("run_core_v5*.sh")),
        ROOT / "src/psr/core_v4/bundle_replay.py",
    ]
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}
