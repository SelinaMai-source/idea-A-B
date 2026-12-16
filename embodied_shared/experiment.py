"""Validation gates, two predeclared interventions and a single locked holdout."""

import sys, json, importlib, platform
from pathlib import Path
from functools import lru_cache
import yaml, numpy as np, torch
from .core import SEEDS, seed_all, atomic, summarize, paired
from .data import SPLITS, REV, CHECKSUMS, cache_path, sha, digest, features

STOP = "STOP (ABORTED)"
PASS = "PASS (SOTA)"


def experiment(name):
    folder = Path(name)
    out = folder / "results"
    cfg = yaml.safe_load((folder / "config.yaml").read_text())
    assert cfg["seeds"] == SEEDS and name == cfg["id"]
    env, base, method = [
        importlib.import_module(name + "." + m)
        for m in ["env_data", "baseline", "method"]
    ]
    assets = {k: {s: sha(cache_path(k, s)) for s in SPLITS} for k in cfg["kinds"]}
    source = {
        str(p): sha(p)
        for p in [
            folder / "config.yaml",
            *[folder / (f + ".py") for f in ["method", "baseline", "env_data"]],
            *[
                Path("embodied_shared") / (f + ".py")
                for f in ["core", "experiment", "data"]
            ],
        ]
    }
    fingerprint = digest([assets, source])
    manifest = out / "run_manifest.json"
    log = out / "seeds.json"
    lock = out / "lock.json"
    for p in (manifest, log, lock):
        if p.exists() and json.loads(p.read_text())["fingerprint"] != fingerprint:
            raise RuntimeError(
                f"{p} input mismatch. Preserve the previous experiment and reserve a fresh holdout before changing a locked protocol."
            )
    if manifest.exists() and json.loads(manifest.read_text())["status"] == "complete":
        print(name, "resuming completed record")
        return
    counts = {s: len(features(cfg["kinds"][0], s)[2]) for s in SPLITS}
    meta = dict(
        fingerprint=fingerprint,
        version=cfg["version"],
        direction=name,
        source=source,
        cache=assets,
        data=CHECKSUMS,
        model_revision=REV,
        quantization="NF4 BF16",
        counts=counts,
        python=platform.python_version(),
        torch=str(torch.__version__),
        status="running",
    )
    atomic(manifest, meta)
    records = (
        json.loads(log.read_text())
        if log.exists()
        else dict(fingerprint=fingerprint, runs={})
    )

    @lru_cache(maxsize=9)
    def build(seed, split, hard):
        seed_all(seed)
        return env.build(seed, split, hard, cfg["params"])

    aggregates = {}

    def evaluate(label, split="dev", hard=True, variant=None, version=0, ablated=False):
        key = f"{split}/{'hard' if hard else 'normal'}/{label}"
        rows = []
        for seed in SEEDS:
            uid = f"{key}/{seed}"
            if uid not in records["runs"]:
                atomic(manifest, {**meta, "current": uid})
                d = build(seed, split, hard)
                seed_all(seed)
                params = {
                    k: v[version] if isinstance(v, list) else v
                    for k, v in (
                        cfg["params"]
                        if variant is None
                        else cfg["variants"][variant]["params"]
                    ).items()
                }
                if variant is None:
                    result = base.run(label, d, params)
                else:
                    result = method.run(
                        d, params, cfg["variants"][variant]["corrected"], ablated
                    )
                assert cfg["primary"] in result and all(
                    np.isfinite(float(x)) for x in result.values()
                )
                records["runs"][uid] = {k: float(v) for k, v in result.items()}
                atomic(log, records)
            rows.append(records["runs"][uid])
        aggregates[key] = summarize(rows)
        return rows

    def column(rows, k):
        return [r[k] for r in rows]

    baselines = cfg["baselines"]
    primary = cfg["primary"]
    normal = {n: evaluate(n, hard=False) for n in baselines}
    hard = {n: evaluate(n) for n in baselines}

    def diagnostic(data):
        values = np.array(column(data[cfg["diagnostic"]], cfg["measure"]))
        if name == "09_DE_TTA":
            values -= np.array(column(data["Source-Only"], cfg["measure"]))
        return values

    change = paired(diagnostic(hard), diagnostic(normal), cfg["adverse"])
    failure = all(x > 0 for x in change["differences"])

    def compare(rows, control):
        diffs = {
            b: paired(column(rows, primary), column(r, primary), cfg["sign"])
            for b, r in control.items()
        }
        safe = all(
            r.get("zero_violation", 1) >= 1 and r.get("constraint_violation", 0) <= 1e-8
            for r in rows
        )
        return dict(
            paired=diffs,
            safe=safe,
            passed=safe and all(v["wins"] for v in diffs.values()),
        )

    variants = {}
    for variant in ["original", "corrected"]:
        state = dict(
            status=STOP,
            rounds=0,
            validation={},
            selected=None,
            test=None,
            reason="diagnosis",
        )
        variants[variant] = state
        if not failure:
            continue
        for i in range(3):
            label = f"{variant}_v{i}"
            comp = compare(evaluate(label, variant=variant, version=i), hard)
            state["validation"][label] = comp
            state["rounds"] = i
            if comp["passed"]:
                state["selected"] = label
                break
        state["reason"] = "validation"
        evaluate(variant + "_ablation", variant=variant, version=0, ablated=True)
    selection = {k: v["selected"] for k, v in variants.items()}
    frozen = dict(fingerprint=fingerprint, selection=selection)
    if lock.exists():
        assert json.loads(lock.read_text()) == frozen
    else:
        atomic(lock, frozen)
    if any(selection.values()):
        control = {n: evaluate(n, "test") for n in baselines}
        for k, label in selection.items():
            if label:
                state = variants[k]
                comp = compare(
                    evaluate(label, "test", variant=k, version=state["rounds"]), control
                )
                state.update(
                    status=PASS if comp["passed"] else STOP, test=comp, reason="holdout"
                )
    metrics = dict(
        config=cfg,
        counts=counts,
        diagnosis=change,
        confirmed=failure,
        variants=variants,
        aggregates=aggregates,
        raw=records["runs"],
        fingerprint=fingerprint,
    )
    atomic(out / "metrics.json", metrics)
    atomic(
        manifest,
        {
            **meta,
            "status": "complete",
            "metrics_sha256": sha(out / "metrics.json"),
            "seeds_sha256": sha(log),
        },
    )
    print(
        name,
        change["differences"],
        [(k, v["status"]) for k, v in variants.items()],
        flush=True,
    )


if __name__ == "__main__":
    experiment(sys.argv[1])
