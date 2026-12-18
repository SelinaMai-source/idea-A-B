"""Versioned experiment receipts. No test job can start from an unapproved dev row."""

import os, json, hashlib
from pathlib import Path
from realv2.core import ROOT, LAB, SEEDS, read, write, digest

STORE = Path(os.environ.get("V3", LAB.parent / "v3"))
DIRS = {"03": "03_NG_CVaR_SI", "05": "05_A_DOS", "10": "10_LC_NBA", "08": "08_DR_CR"}
MODULE = {"03": "risk", "05": "stop", "10": "align", "08": "reflect"}
DEV = 17


def hashfile(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(stage):
    files = [
        Path(__file__),
        Path(__file__).with_name(MODULE[stage] + ".py"),
        ROOT / "env_v3.sh",
        ROOT / "realv2/core.py",
        ROOT / "realv2/panel/common.py",
    ]
    for name in {
        "03": ["physics", "risk"],
        "05": ["stop", "cook", "kitchen"],
        "08": ["reflection", "alf_bridge"],
        "10": [],
    }[stage]:
        files.append(ROOT / "realv2/panel" / f"{name}.py")
    if stage == "10":
        files.extend(sorted((ROOT / "10_LC_NBA").glob("*.py")))
        files.append(ROOT / "10_LC_NBA/config.yaml")
        files.extend(sorted(Path(__file__).parent.glob("judge*.py")))
    return {str(p.relative_to(ROOT)): hashfile(p) for p in files}


def directory(stage):
    manifest = source(stage)
    key = digest(json.dumps(manifest, sort_keys=True))[:16]
    root = STORE / "runs" / stage / key
    if not (root / "sources.json").exists():
        write(root / "sources.json", manifest)
    assert read(root / "sources.json") == manifest
    return root


def lock(root, rev, decision):
    if decision["failed"] or decision["seed"] != DEV or decision["revision"] != rev:
        raise ValueError("failed smoke")
    receipt = root / f"dev-r{rev}.json"
    if read(receipt) != decision:
        raise ValueError("dev changed")
    freeze = {"key": root.name, "revision": rev, "dev_sha256": hashfile(receipt)}
    file = root / "freeze.json"
    if file.exists() and read(file) != freeze:
        raise ValueError("lock mismatch")
    if not file.exists():
        write(file, freeze)


def allow(root, seed, rev):
    if seed == DEV:
        if (root / "freeze.json").exists():
            raise ValueError("dev is frozen")
        return "dev"
    frozen = read(root / "freeze.json")
    receipt = root / f"dev-r{rev}.json"
    if (
        seed not in SEEDS
        or frozen
        != {"key": root.name, "revision": rev, "dev_sha256": hashfile(receipt)}
        or read(receipt)["failed"]
    ):
        raise ValueError("no authorization")
    return "test"


def experiment(alg):
    root = directory(alg.STAGE)
    out = root / "result.json"
    if out.exists():
        return read(out)
    runs = []
    for rev, reason in enumerate(alg.ROUNDS):
        path = root / f"dev-r{rev}.json"
        print("dev", alg.STAGE, root.name, rev, reason, flush=True)
        if not path.exists():
            row = alg.panel(root, DEV, rev)
            row.update(seed=DEV, revision=rev, reason=reason, failed=alg.fail(row))
            write(path, row)
        decision = read(path)
        if decision["failed"] != alg.fail(decision) or decision["reason"] != reason:
            raise RuntimeError("gate drift")
        runs.append(decision)
        print("decision", rev, decision["failed"], flush=True)
        if not decision["failed"] or decision.get("blocked"):
            break
    tests = []
    if not decision["failed"]:
        lock(root, rev, decision)
        for seed in SEEDS[:3] if alg.STAGE in ("10", "08") else SEEDS:
            dest = root / f"test-{seed}.json"
            if not dest.exists():
                t = alg.panel(root, seed, rev)
                t.update(seed=seed, revision=rev)
                write(dest, t)
            tests.append(read(dest))
    if source(alg.STAGE) != read(root / "sources.json"):
        raise ValueError("source drift")
    result = dict(
        stage=alg.STAGE,
        full=alg.FULL,
        metrics=alg.METRICS,
        ablations=alg.ABLATIONS,
        primary=alg.PRIMARY,
        dev=runs,
        test=tests,
        key=root.name,
        sources=read(root / "sources.json"),
        protocol=alg.PROTOCOL,
        locked=not bool(tests),
    )
    write(out, result)
    return read(out)
