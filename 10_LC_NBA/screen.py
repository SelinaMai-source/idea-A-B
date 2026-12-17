"""Fit one independent judge per authorized source and replay the fixed predictions."""

from realv2.core import write, read
from .env_data import SOURCE, ACTIVE, DATA, sha, load, C, build
from .guards import judge_pass, fallback_allowed, adequate


def evaluate():
    import numpy as np
    from . import preference as p
    from .evaluation import inference
    from .judges import clear

    if not (DATA / "audit.json").exists():
        build()
    root = p.folder()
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
    write(DATA / "screen.json", result)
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
