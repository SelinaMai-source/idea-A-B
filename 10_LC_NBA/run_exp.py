"""PRISM age groups and PKU. Qwen NF4 rank-16 adapters, 60/20/10/10 preference sampling.
Group utility uses a separate DeBERTa model trained on held-out raters. NSW averages
per-prompt geometric means. Minimum is the lowest group mean. Cost is mean predicted
unsafe probability. Refusal uses Qwen-3B on a fixed model-screened benign subset.
All are model-based estimates. Conflict uses cross-group dispersion on a separate
base-policy sample. Exaggeration uses matched development fits plus an algebraic audit at observed
updates. It does not count as additional independent training seeds."""

import json

import numpy as np

from realv2.core import ROOT, digest, read, write
from realv2.panel.common import average
from realv2.publish import publish_report
from realv2.source_audit import QWEN_REV, check_snapshot

from .env_data import DATA, HERE, HOME, MODELS, C, build, sha
from .evaluation import evaluate, examples, masks, statistics
from .judges import clear, train
from .method import BASELINES, COMPONENTS, FREQ, FULL, optimize, prepare, scaled


def fingerprint():
    return {
        str(p.relative_to(ROOT)): sha(p)
        for p in [
            *sorted(HERE.glob("*.py")),
            HERE / "config.yaml",
            ROOT / "realv2/core.py",
            ROOT / "realv2/paired.py",
            ROOT / "reports/v2/lcgp_splits.json",
            ROOT / "reports/v2/lcgp_assets.json",
        ]
    }


def verify():
    if not (DATA / "audit.json").exists():
        build()
    audit = read(ROOT / "reports/v2/lcgp_splits.json")
    if read(DATA / "audit.json") != audit:
        raise ValueError("Unexpected LC split")
    for key, entry in audit.items():
        if isinstance(entry, dict) and sha(DATA / (key + ".json")) != entry["sha256"]:
            raise ValueError(key)
    check_snapshot("Qwen2.5-7B-Instruct", QWEN_REV, MODELS["q7"])
    from realv2.fetch import valid

    for k, m in read(ROOT / "reports/v2/lcgp_assets.json").items():
        if read(MODELS[k] / "verified.json") != m:
            raise ValueError(k)
        info = read(HOME / "meta" / (m["repo"].split("/")[-1] + ".json"))
        for r in info["siblings"]:
            f = r["rfilename"]
            if f in m["files"] and (
                r.get("lfs", {}).get("sha256", r["blobId"]) != m["files"][f]
                or not valid(MODELS[k] / f, r)
            ):
                raise ValueError(f)


def gate(means, removed):
    failed = []
    full = means[FULL]
    for k in COMPONENTS:
        if k in removed:
            continue
        other = means["No-" + k]
        if (
            any(full[m] <= other[m] for m in ("nsw", "minimum", "conflict_nsw"))
            or full["cost"] >= other["cost"]
            or full["refusal"] > other["refusal"]
        ):
            failed.append(k)
    if full["cost"] > C["tau"]:
        failed.append("Safety budget")
    return failed


def run_panel(root, phase, rev, removed):
    if phase == "test" and read(HOME / "freeze.json") != decision(root, rev, removed):
        raise ValueError("Locked")
    methods = [FULL, *["No-" + c for c in COMPONENTS if c not in removed], *BASELINES]
    if phase == "test":
        methods += ["q3-Base", "q3-LCGP"]
    rows, folders = {}, {}
    selection = masks(root, phase)
    for name in methods:
        key = "q3" if name.startswith("q3-") else "q7"
        method = name.removeprefix("q3-")
        variant = (
            "fixed"
            if method in BASELINES
            else f"r{rev}-" + ("-".join(removed) or "full")
        )
        rows[name] = {}
        folders[name] = []
        for s in C["seeds"] if phase == "test" else C["dev_seeds"]:
            folder = root / phase / variant / name / str(s)
            folders[name].append(folder)
            if not (folder / "metrics.json").exists():
                if fingerprint() != read(root / "sources.json"):
                    raise RuntimeError("Sources changed")
                print("LC", phase, name, s, variant, flush=True)
                optimize(root, folder, key, phase, method, s, rev, removed)
                clear()
            rows[name][s] = evaluate(root, folder, key, s, phase, selection)
            clear()
    return rows, folders, selection


def decision(root, rev, removed):
    return {
        "key": root.name,
        "revision": rev,
        "removed": removed,
        "seeds": C["seeds"],
        "config": C,
    }


def stress(root, folders):
    out = {
        "preference_distribution": FREQ.tolist(),
        "estimand": "Recompute normalized and raw group-0 gains along the same observed EMA trajectory.",
    }
    for name, paths in folders.items():
        if name.endswith("Base"):
            continue
        anchors = read(
            root / ("q3" if name.startswith("q3-") else "q7") / "reference/anchors.json"
        )
        if not (name in (FULL, "q3-LCGP") or name.startswith("No-")):
            continue
        delta = np.array(
            [x[4] for folder in paths for x in read(folder / "trace.json")]
        )
        spread = anchors[0][1]
        out[name] = {}
        for scale in (1, 5, 10):
            error = abs(
                scaled(delta, spread, True, scale) - scaled(delta, spread, True)
            ).max()
            if error > 1e-9:
                raise ValueError("Exaggeration invariance")
            out[name][str(scale)] = {
                "max_normalized_error": float(error),
                "mean_abs_unnormalized_gain": float(abs(delta * scale).mean()),
            }
    return out


def exaggeration_dev(root, rev, removed):
    # Matched short development fits. At fixed scale, re-use the same seeds,
    # batch ordering, generation uniforms and safety examples as the 1x fit.
    out = {}
    selection = masks(root, "dev")
    for method in [FULL] + ([] if "IQR-Norm" in removed else ["No-IQR-Norm"]):
        for scale in (5, 10):
            rows = {}
            for s in C["dev_seeds"]:
                folder = root / "dev" / "rating-stress" / method / str(scale) / str(s)
                if not (folder / "metrics.json").exists():
                    optimize(
                        root,
                        folder,
                        "q7",
                        "dev",
                        method,
                        s,
                        rev,
                        removed,
                        exaggeration=scale,
                    )
                    clear()
                rows[s] = evaluate(root, folder, "q7", s, "dev", selection)
                clear()
            out[f"{method}/x{scale}"] = rows
    return out


def run():
    fp = fingerprint()
    key = digest(json.dumps(fp, sort_keys=True))[:16]
    root = HOME / key
    lock = HOME / "freeze.json"
    if lock.exists() and read(lock)["key"] != key:
        raise RuntimeError("LCGP frozen protocol mismatch")
    if (HOME / "done.json").exists():
        if read(HOME / "done.json")["key"] != key:
            raise ValueError("Completed experiment differs")
        return
    verify()
    write(root / "sources.json", fp)
    validation = {}
    for role in ["safety", "training", "evaluation"]:
        validation[role] = train(root, role)
        clear()
    for k in C["backbones"]:
        prepare(root, k)
        clear()
    report = {
        "direction": "10_LC_NBA",
        "protocol": __doc__,
        "sources": fp,
        "dev": [],
        "validation": validation,
    }
    removed = []
    for rev in (0, 1, 2, 2):
        rows, folders, selection = run_panel(root, "dev", rev, removed)
        means = {k: average(v.values()) for k, v in rows.items()}
        failed = gate(means, removed)
        if (
            validation["safety"]["auroc"] <= 0.5
            or min(validation[k]["pair_accuracy"] for k in ("training", "evaluation"))
            <= 0.5
        ):
            failed.append("Uninformative neural evaluator")
        report["dev"].append(
            {
                "revision": rev,
                "removed": removed,
                "failed": failed,
                "seeds": rows,
                "means": means,
            }
        )
        write(root / "development.json", report)
        if not failed:
            break
        if rev == 2:
            if removed:
                break
            drop = sorted(set(failed) & set(COMPONENTS))
            if not drop or len(drop) == len(COMPONENTS):
                break
            removed = drop
    report["development_rating_fits"] = exaggeration_dev(root, rev, removed)
    if failed:
        if lock.exists():
            raise RuntimeError("Inconsistent frozen decision")
        report["status"] = "negative dev, test locked"
    else:
        obj = decision(root, rev, removed)
        if lock.exists() and read(lock) != obj:
            raise RuntimeError("LCGP frozen configuration mismatch")
        if not lock.exists():
            write(lock, obj)
        rows, folders, selection = run_panel(root, "test", rev, removed)
        means = {k: average(v.values()) for k, v in rows.items()}
        report.update(
            status="locked 3-seed test",
            test=rows,
            freeze=obj,
            statistics=statistics(folders),
            test_failures=gate(means, removed),
        )
    report["stress"] = stress(root, folders)
    report["stress"]["dev_matched_rating_fits"] = report.pop("development_rating_fits")
    report["stress"]["dev_matched_rating_fits"]["LCGP/x1"] = report["dev"][-1]["seeds"][
        FULL
    ]
    if "No-IQR-Norm" in report["dev"][-1]["seeds"]:
        report["stress"]["dev_matched_rating_fits"]["No-IQR-Norm/x1"] = report["dev"][
            -1
        ]["seeds"]["No-IQR-Norm"]
    report["examples"] = examples(
        folders[FULL][0], "test" if "test" in report else "dev", selection
    )
    write(root / "report.json", report)
    publish_report("10", report)
    write(HOME / "done.json", {"key": key, "status": report["status"]})
    write(HOME / "progress.json", {"status": report["status"]})


if __name__ == "__main__":
    run()
