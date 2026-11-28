import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "download_urls", ROOT / "cache/dppo/script/download_url.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
import gdown

records = []
for task in ["can", "square"]:
    p = ROOT / "data" / task
    p.mkdir(parents=True, exist_ok=True)
    c = SimpleNamespace(
        env=task,
        env_name=task,
        train_dataset_path=f"mh/{task}/train.npz",
        normalization_path=f"mh/{task}/normalization.npz",
    )
    url = m.get_dataset_download_url(c)
    norm = m.get_normalization_download_url(c)
    entry = {
        "task": task,
        "dataset_url": url,
        "normalization_url": norm,
        "variant": "MH lowdim",
    }
    try:
        have_data = any(p.rglob("train.npz"))
        have_norm = any(p.rglob("normalization.npz"))
        files = (
            []
            if have_data
            else gdown.download_folder(
                url, output=str(p) + "/", quiet=False, remaining_ok=False
            )
        )
        if files is None:
            raise RuntimeError("gdown returned no files")
        if not have_norm and not any(p.rglob("normalization.npz")):
            gdown.download(
                norm, output=str(p / "normalization.npz"), fuzzy=True, quiet=False
            )
        # Preserve a possible folder nesting without copying datasets.
        for f in p.rglob("*.npz"):
            if f.parent != p and not (p / f.name).exists():
                (p / f.name).symlink_to(f.relative_to(p))
        from psr.data import audit

        entry["audit"] = audit(task)
        entry["status"] = "VALIDATED"
    except Exception as e:
        entry.update(status="BLOCKED_DOWNLOAD", error=repr(e))
        print(entry, flush=True)
    records.append(entry)
(ROOT / "results/data_download.json").write_text(json.dumps(records, indent=2) + "\n")
