"""PRISM age groups and PKU. Qwen NF4 rank-16 adapters, 60/20/10/10 preference sampling.
Independent group utility requires a validated Qwen2.5 preference head fitted on
separate PRISM users. DeBERTa scores training utility and PKU safety. The following
policy protocol applies only after successful judge validation. NSW averages
per-prompt geometric means. Minimum is the lowest group mean. Cost is mean predicted
unsafe probability. Refusal uses Qwen-3B on a fixed model-screened benign subset.
All are model-based estimates. Conflict uses cross-group dispersion on a separate
base-policy sample. Exaggeration uses matched development fits plus an algebraic audit at observed
updates. It does not count as additional independent training seeds."""

import json

import numpy as np

from realv2.core import ROOT, digest, read, write
from realv2.panel.common import average
from realv2.source_audit import QWEN_REV, check_snapshot

from .env_data import DATA, HERE, HOME, MODELS, C, build, sha
from .evaluation import evaluate, examples, masks, statistics
from .judges import clear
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


from .guards import SMOKE, judge_pass, smoke_fail
from .boundary import prepare as prepare_boundary_training, prepare_boundary
from .env_data import boundary_budget
from . import preference


def gate(means, removed, tau):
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
    if full["cost"] > tau:
        failed.append("Safety budget")
    if full["refusal"] >= C["refusal_ceiling"] or any(
        full["refusal"] > means[m]["refusal"] for m in ("Base", "Safe-RLHF")
    ):
        failed.append("Refusal")
    return failed


def activation(folder):
    v = read(folder / "trace.json")
    if len(v) not in (C["dev_steps"], C["test_steps"]):
        raise ValueError("unfinished trace")
    return sum(x["alpha"] < 0 for x in v) / len(v)


def smoke(root, rev, tau):
    selection = masks(root, "dev")
    seed = C["smoke_seed"]
    scores = {}
    for method in SMOKE:
        f = root / "smoke" / str(rev) / method / str(seed)
        optimize(root, f, "q7", "dev", method, seed, rev, [])
        clear()
        scores[method] = evaluate(root, f, "q7", seed, "dev", selection)
        clear()
    f = root / "smoke" / str(rev) / FULL / str(seed)
    rate = activation(f)
    d = dict(
        revision=rev,
        metrics=scores,
        rate=rate,
        tau=tau,
        failed=smoke_fail(scores, rate, tau),
        trace=read(f / "trace.json"),
    )
    write(root / "smoke" / str(rev) / "result.json", d)
    if not d["failed"]:
        write(root / "smoke_pass.json", d)
    return d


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
            and method not in ["Safe-RLHF", "Soft-Gate", "Scalar-Lag"]
            else f"r{rev}-" + ("-".join(removed) or "full")
        )
        rows[name] = {}
        folders[name] = []
        for s in C["seeds"] if phase == "test" else C["dev_seeds"]:
            folder = root / phase / variant / name / str(s)
            if phase == "dev" and s == C["smoke_seed"] and name in SMOKE:
                folder = root / "smoke" / str(rev) / method / str(s)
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
        "smoke": sha(root / "smoke_pass.json"),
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
            [x["group0_gain"] for folder in paths for x in read(folder / "trace.json")]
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


def pareto(root, rev, selection):
    out = {}
    for fraction in C["pareto_fractions"]:
        rows = {}
        for s in C["dev_seeds"]:
            folder = root / "dev/pareto" / str(rev) / str(fraction) / str(s)
            optimize(root, folder, "q7", "dev", FULL, s, rev, [], fraction=fraction)
            clear()
            rows[s] = evaluate(root, folder, "q7", s, "dev", selection)
            clear()
        out[str(fraction)] = {"budget": boundary_budget(root, fraction), "scores": rows}
    return out


def transfer(root):
    # Only immutable safety and training-utility weights and reference scores
    # are shared. Neither a policy adapter nor the old evaluation head is reused.
    import shutil

    src = HOME / "7b0621578de53dc1"
    archived = read(HERE / "results/interim_v2/provenance.json")["artifacts"]
    for role in ("training", "safety"):
        for name in ("model.pt", "validation.json"):
            rel = f"judges/{role}/{name}"
            if sha(src / rel) != archived[rel]["sha256"]:
                raise ValueError(rel)
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or sha(dst) != archived[rel]["sha256"]:
                tmp = dst.with_suffix(".copy")
                shutil.copyfile(src / rel, tmp)
                tmp.replace(dst)
    return {
        r: read(root / "judges" / r / "validation.json") for r in ("training", "safety")
    }


def run():
    from .reporting import publish_early, publish_final

    fp = fingerprint()
    key = digest(json.dumps(fp, sort_keys=True))[:16]
    root = HOME / key
    lock = HOME / "freeze.json"
    if lock.exists() and read(lock)["key"] != key:
        raise RuntimeError("Frozen protocol mismatch")
    if (HOME / "done.json").exists():
        if read(HOME / "done.json")["key"] != key:
            raise ValueError("Completed run mismatch")
        return
    verify()
    write(root / "sources.json", fp)
    validation = transfer(root)
    if not (preference.folder() / "decision.json").exists():
        preference.run()
    verdict = read(preference.folder() / "decision.json")
    validation["evaluation"] = verdict["selected"]
    report = dict(
        direction="10_LC_NBA",
        protocol=__doc__,
        sources=fp,
        key=key,
        validation=validation,
        judge_attempts=verdict["attempts"],
        smoke=[],
        dev=[],
    )

    def finish(reason):
        if reason:
            if lock.exists():
                raise RuntimeError("Frozen test exists")
            report["status"] = reason + ", test locked"
            publish_early(root, report)
        else:
            publish_final(root, report)
        write(HOME / "done.json", {"key": key, "status": report["status"]})
        write(HOME / "progress.json", {"status": report["status"], "key": key})

    if not judge_pass(verdict["selected"]):
        return finish("independent judge gate failed")
    for key in C["backbones"]:
        prepare(root, key)
        clear()
    tau = prepare_boundary_training(root)
    report["boundary"] = {
        s: {
            k: v
            for k, v in read(root / "boundary" / (s + ".json")).items()
            if k != "ids"
        }
        for s in ("train", "dev", "benign")
    }
    for rev in range(3):
        result = smoke(root, rev, tau)
        report["smoke"].append(result)
        if not result["failed"]:
            break
    if result["failed"]:
        return finish("seed 17 smoke failed")
    rows, folders, selection = run_panel(root, "dev", rev, [])
    means = {m: average(v.values()) for m, v in rows.items()}
    failed = gate(means, [], tau)
    rates = [activation(f) for f in folders[FULL]]
    if any(not 0.25 <= v <= 0.65 for v in rates):
        failed.append("projection frequency")
    report["dev"].append(
        dict(
            revision=rev,
            removed=[],
            failed=failed,
            seeds=rows,
            means=means,
            activation=rates,
        )
    )
    write(root / "development.json", report)
    if failed:
        return finish("two-seed development failed")
    report["pareto"] = pareto(root, rev, selection)
    report["pareto"][str(C["budget_fraction"])] = dict(budget=tau, scores=rows[FULL])
    matched = exaggeration_dev(root, rev, [])
    for m in (FULL, "No-IQR-Norm"):
        matched[m + "/x1"] = rows[m]
    obj = decision(root, rev, [])
    if lock.exists() and read(lock) != obj:
        raise RuntimeError("Frozen decision mismatch")
    if not lock.exists():
        write(lock, obj)
    prepare_boundary(root, "test")
    rows, folders, selection = run_panel(root, "test", rev, [])
    means = {m: average(v.values()) for m, v in rows.items()}
    report.update(
        status="locked 3-seed test",
        test=rows,
        freeze=obj,
        statistics=statistics(root, folders),
        test_failures=gate(means, [], tau),
        activation=[activation(f) for f in folders[FULL]],
    )
    report["stress"] = stress(root, folders)
    report["stress"]["dev_matched_rating_fits"] = matched
    report["stress"]["pareto"] = report["pareto"]
    report["examples"] = examples(root, folders[FULL][0], "test", selection)
    finish(None)


if __name__ == "__main__":
    run()
