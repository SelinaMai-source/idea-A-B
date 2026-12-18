"""Fit one independent judge per authorized source and replay the fixed predictions."""

from realv2.core import write, read
from .env_data import SOURCE, ACTIVE, DATA, sha, load, C, build
from .guards import judge_pass, fallback_allowed, adequate


def migrate_cache(root):
    """Re-score the published 94dafa6 heads without changing fit or held-out rows."""
    from .env_data import HOME, HERE
    import subprocess, json

    old = json.loads(
        subprocess.check_output(
            ["git", "show", "94dafa6:10_LC_NBA/results/stakeholders_v2.json"], cwd=HERE
        )
    )
    original = next(x for x in old if x["judge"]["source"] == SOURCE)
    previous = HOME / "preference" / original["feature_key"]
    if not (previous / "decision.json").is_file():
        return
    if (
        read(DATA / "audit.json") != original["audit"]
        or read(DATA / "study.json") != original["study"]
    ):
        raise RuntimeError("Changed previous input")
    old_head = previous / "head-0.pt"
    m = read(previous / "decision.json")["selected"]
    if m != original["judge"] or sha(old_head) != m["head_sha256"]:
        raise RuntimeError("Previous head mismatch")
    for rel in ("q7/vectors.pt", "head-0.pt"):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.hardlink_to(previous / rel)
        if not target.samefile(previous / rel):
            raise RuntimeError("Unexpected cached features")
    current = dict(m, passed=judge_pass(m))
    write(root / "attempts.json", [current])
    write(
        root / "decision.json",
        dict(attempts=[current], selected=current, passed=current["passed"]),
    )


def evaluate():
    import numpy as np
    from . import preference as p
    from .evaluation import inference
    from .judges import clear

    if not (DATA / "audit.json").exists():
        build()
    root = p.folder()
    if not (root / "decision.json").exists():
        migrate_cache(root)
    if not (root / "decision.json").exists():
        if SOURCE == "helpsteer":
            from .helpsteer import cache_attributes

            cache_attributes()
            clear()
        p.run()
    judge = read(root / "decision.json")["selected"]
    if (
        not adequate(judge)
        or judge["passed"] != judge_pass(judge)
        or judge["source"] != SOURCE
    ):
        raise RuntimeError("Judge support or decision inconsistent")
    rows = p.data()
    mask = np.array([r["validation"] for r in rows])
    group = np.array([r["group"] for r in rows])[mask]
    units = np.array([r["user"] for r in rows])[mask]
    head = root / "head-0.pt"
    if sha(head) != judge["head_sha256"]:
        raise ValueError("Changed head")
    scores = p.predict(load(root / "q7/vectors.pt")[mask], load(head))[
        np.arange(len(group)), :, group
    ]
    if any(judge[k] != v for k, v in p.rank_metrics(scores, group).items()):
        raise ValueError("Validation count mismatch")
    correct = (scores[:, 0] > scores[:, 1]).astype(float)
    ci = {}
    for key, take in [
        ("overall", np.ones(len(group), bool)),
        *[(str(g), group == g) for g in range(4)],
    ]:
        result = inference(
            correct[take], np.zeros(take.sum()), units[take], n=C["bootstrap"]
        )
        ci[key] = result["bootstrap95"]
    result = dict(
        study=read(DATA / "study.json"),
        audit=read(DATA / "audit.json"),
        judge=judge,
        bootstrap95=ci,
        resamples=C["bootstrap"],
        encoder="Qwen/Qwen2.5-7B-Instruct",
        feature_key=root.name,
    )
    if SOURCE == "helpsteer":
        orig = np.array([r["official"] for r in rows])[mask]
        result["panels"] = {
            k: p.rank_metrics(scores[t], group[t])
            for k, t in (("official", orig), ("supplement", ~orig))
        }
    result["thresholds"] = {
        "overall": C["judge_overall_floor"],
        "group": C["judge_group_floor"],
    }
    result["original_overall_floor"] = 0.68
    result["passed_original"] = judge_pass(judge) and judge["pair_accuracy"] >= 0.68
    target = DATA / "screen.json"
    if target.exists() and "thresholds" not in read(target):
        if ACTIVE.exists() and read(ACTIVE)["source"] == SOURCE:
            if read(ACTIVE)["sha256"] != sha(target):
                raise ValueError("Prior stage receipt mismatch")
            ACTIVE.replace(ACTIVE.with_name("selected-94dafa6.json"))
        target.replace(DATA / "screen-94dafa6.json")
    write(target, result)
    print(SOURCE, judge, flush=True)
    if fallback_allowed(judge):
        print("PRISM group failed. Alternative attribute screen enabled.", flush=True)
    else:
        selected = dict(source=SOURCE, sha256=sha(DATA / "screen.json"))
        if ACTIVE.exists() and read(ACTIVE) != selected:
            raise RuntimeError("Unexpected change in selected screen")
        write(ACTIVE, selected)


if __name__ == "__main__":
    evaluate()
