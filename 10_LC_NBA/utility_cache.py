"""Cache only training-side utility weights by data, trainer and configuration."""

from realv2.core import digest, read, write
from .env_data import HOME, DATA, SOURCE, HERE, sha, MODELS
from .guards import judge_ready
from .judges import train, clear


def location():
    keys = [
        sha(DATA / "audit.json"),
        sha(DATA / "screen.json"),
        sha(MODELS["deberta"] / "verified.json"),
    ]
    keys.extend(sha(HERE / k) for k in ["judges.py", "env_data.py", "config.yaml"])
    return HOME / "training-utility" / digest("|".join(keys))[:16]


def prepare_training():
    judge_ready()
    root = location()
    print("training-side utility", SOURCE, root.name, flush=True)
    metrics = train(root, "training")
    clear()
    path = root / "judges/training"
    current = {k: sha(path / k) for k in ("model.pt", "validation.json")}
    if (root / "hashes.json").exists() and read(root / "hashes.json") != current:
        raise ValueError("Utility weights changed")
    write(root / "hashes.json", current)
    print("utility fit complete", metrics, flush=True)
    return root


def attach(root):
    cache = prepare_training()
    for k, h in read(cache / "hashes.json").items():
        relative = "judges/training/" + k
        p = root / relative
        p.parent.mkdir(exist_ok=True, parents=True)
        if not p.exists():
            p.hardlink_to(cache / relative)
        if sha(p) != h:
            raise ValueError(p)
    return read(root / "judges/training/validation.json")


if __name__ == "__main__":
    prepare_training()
