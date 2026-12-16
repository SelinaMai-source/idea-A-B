"""CoTTA Table 2 and the separate Tent WRN example. No changes to upstream code."""

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from .long import BASE, ROOT, save, sha
from .protocol import SEEDS, digest

ARCHIVE = BASE / "data/CIFAR-10-C.tar"
DATA = BASE / "data/CIFAR-10-C"
MODEL_DIR = BASE / "models/robustbench"
WEIGHT = MODEL_DIR / "cifar10/corruptions/Standard.pt"
DATA_SHA = "c72763e101c723b7c507b96205f7e938912a5d587376173b825850cf3cb876a7"
WEIGHT_SHA = "6ed1c75dad63e8ebdbef365020dd1a7eee5e79cf8a1438bd3bdc3b9c7aab3d44"
PYTHON = BASE / "envs/py39/bin/python"
REPOS = BASE / "repos"
TAGS = {
    "tent-code": "e9e926a668d85244c66a6d5c006efbd2b82e83e8",
    "cotta-code": "c212a204b32be4005092e4323105a24a29ad2952",
    "autoattack-code": "9b264b52bb65c373373727f532865a5551ab9c02",
    "robustbench-code": "4d73272b1c6017b98b33148eaea93e5d71c311e0",
}
ORDER = "gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur snow frost fog brightness contrast elastic_transform pixelate jpeg_compression".split()
# The first entry is the author's WRN example, not the R-26 Tent paper model.
TARGETS = {
    "tent_wrn": 18.6,
    "source": 43.5,
    "norm": 20.4,
    "tent_continual": 20.7,
    "cotta": 16.2,
}
SPREAD = 0.1


def prepare():
    if sha(ARCHIVE) != DATA_SHA or sha(WEIGHT) != WEIGHT_SHA:
        raise ValueError("Archive or WRN-28 weight checksum")
    manifest = BASE / "source/cifar_members.json"
    if not DATA.exists():
        with (
            tempfile.TemporaryDirectory(dir=DATA.parent) as temp,
            tarfile.open(ARCHIVE) as tar,
        ):
            for name in [*ORDER, "labels"]:
                member = tar.getmember(f"CIFAR-10-C/{name}.npy")
                if not member.isfile():
                    raise ValueError("Unexpected archive structure")
                with (
                    tar.extractfile(member) as src,
                    (Path(temp) / (name + ".npy")).open("xb") as dest,
                ):
                    shutil.copyfileobj(src, dest)
            save(manifest, {p.name: sha(p) for p in Path(temp).glob("*.npy")})
            Path(temp).rename(DATA)
    expected = json.loads(manifest.read_text())
    if set(expected) != {k + ".npy" for k in [*ORDER, "labels"]} or any(
        sha(DATA / k) != v for k, v in expected.items()
    ):
        raise ValueError("CIFAR-10-C member drift")
    alias = DATA.with_name("cifar10c")
    if not alias.exists():
        alias.symlink_to(DATA, target_is_directory=True)
    if alias.resolve() != DATA:
        raise ValueError("Unexpected RobustBench v0.1 directory")
    return expected


def parse(key, text):
    rows = []
    for name, level, pct in re.findall(
        r"error % \[([a-z_]+)([1-5])\]: ([\d.]+)%", text
    ):
        rows.append(dict(corruption=name, severity=int(level), error_pct=float(pct)))
    return dict(rows=rows, mean=validate(key, rows))


def validate(key, rows):
    severity = [5, 4, 3, 2, 1] if key == "tent_wrn" else [5]
    if [(r["corruption"], r["severity"]) for r in rows] != [
        (c, s) for s in severity for c in ORDER
    ]:
        raise ValueError("Incomplete evaluation, repetitions or incorrect ordering")
    if not all(0 <= r["error_pct"] <= 100 for r in rows):
        raise ValueError("Invalid error rate")
    return statistics.mean(r["error_pct"] for r in rows if r["severity"] == 5)


def seeds(key):
    return SEEDS if key == "cotta" else (1,)


def combine(key, runs):
    if [run["seed"] for run in runs] != list(seeds(key)):
        raise ValueError("Missing, extra or out-of-order random seeds")
    means = []
    for run in runs:
        value = validate(key, run["rows"])
        if value != run["mean"]:
            raise ValueError("Incorrect seed score")
        means.append(value)
    return dict(
        mean=statistics.mean(means),
        sample_std=statistics.stdev(means) if len(runs) > 1 else None,
        seconds=sum(run["seconds"] for run in runs),
        n=sum(len(run["rows"]) * 10000 for run in runs),
    )


def run(key):
    example = key == "tent_wrn"
    paths = [BASE / "envs/cotta", REPOS / "autoattack-code"]
    if example:
        paths.append(REPOS / "robustbench-code")
    source = "tent-code" if example else "cotta-code"
    directory = REPOS / source if example else REPOS / source / "cifar"
    revisions = {name: TAGS[name] for name in [source, *[p.name for p in paths[1:]]]}
    for name, rev in revisions.items():
        repo = REPOS / name
        if (
            subprocess.check_output(
                ["git", "-C", repo, "rev-parse", "HEAD"], text=True
            ).strip()
            != rev
        ):
            raise ValueError("Code revision differs")
        subprocess.run(["git", "-C", repo, "diff", "--exit-code", "HEAD"], check=True)
    cfg = (
        "cfgs/tent.yaml"
        if example
        else "cfgs/cifar10/" + ("tent" if key == "tent_continual" else key) + ".yaml"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)))
    wrapper = Path(__file__).with_name("cifar_resume.py")
    cmd = [
        str(PYTHON),
        str(wrapper),
        "--cfg",
        cfg,
        "DATA_DIR",
        str(DATA.parent),
        "CKPT_DIR",
        str(MODEL_DIR),
        "SAVE_DIR",
        str(BASE / "artifacts/cifar" / key),
    ]
    inputs = prepare()
    target = ROOT / "reproduction" / f"cifar_{key}.json"
    sig = dict(
        source=revisions,
        config_sha256=sha(directory / cfg),
        dataset_sha256=DATA_SHA,
        model_sha256=WEIGHT_SHA,
        files=inputs,
        reference=TARGETS[key],
        batch=200,
        n_per_condition=10000,
        runner_sha256=sha(Path(__file__)),
        resume_sha256=sha(wrapper),
        environment="Python 3.9.7 / torch 1.10.0+cu113 / torchvision 0.11.1+cu113 / numpy 1.19.5",
    )
    folder = BASE / "artifacts/cifar" / key / digest(sig)
    runs = []
    for seed in seeds(key):
        command = cmd + (["RNG_SEED", str(seed)] if key == "cotta" else [])
        path = folder / f"{seed}.json"
        if not path.exists():
            checkpoint = path.with_suffix(".pt")
            environment = dict(
                env,
                CIFAR_CHECKPOINT=str(checkpoint),
                CIFAR_FINGERPRINT=digest([sig, command, seed]),
                CIFAR_BATCHES=str(3750 if example else 750),
            )
            save(path, run_seed(key, seed, command, environment, directory))
            checkpoint.unlink(missing_ok=True)
        run = json.loads(path.read_text())
        if run["command"] != command:
            raise ValueError("Changed upstream command")
        runs.append(run)
    summary = combine(key, runs)
    save(target, dict(**sig, **summary, runs=runs))
    print(key, summary, flush=True)


def run_seed(key, seed, cmd, env, directory):
    print("starting", key, seed, flush=True)
    started = time.monotonic()
    log = []
    with subprocess.Popen(
        cmd,
        env=env,
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        for line in process.stdout:
            log.append(line)
            if "error %" in line or line.startswith("checkpoint "):
                print(key, line.rstrip(), flush=True)
        if process.wait():
            print("".join(log[-25:]))
            raise subprocess.CalledProcessError(process.returncode, cmd)
    result = parse(key, "".join(log))
    (prior,) = [
        float(line.split()[1]) for line in log if line.startswith("previous_seconds ")
    ]
    return dict(
        **result, seed=seed, command=cmd, seconds=prior + time.monotonic() - started
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=[*TARGETS, "prepare"])
    key = parser.parse_args().method
    if key == "prepare":
        print(prepare())
    else:
        run(key)
