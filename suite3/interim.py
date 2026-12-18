"""Publish complete matched development cells while the 03 queue continues."""

import sys, time, traceback
from .base import ROOT, DIRS, read, write, directory
from . import risk
from .publish import push


def snapshot(watching=False):
    root = directory("03")
    out = ROOT / DIRS["03"] / "results" / "dev_v3"
    out.mkdir(exist_ok=True, parents=True)
    file = out / "completed.json"
    lines = [
        "# Safety-Gymnasium · development only",
        "Only complete six-method cells appear below. Partial results cannot unlock test data. Each evaluation averages 40 native episodes after 20,000 training steps.",
        "| Revision | Task | Noise | Method | CVaR | Return | Physical cost | Gate rate |",
        "|---:|---|---:|---|---:|---:|---:|---:|",
    ]
    rows = []
    for rev in range(3):
        for l in risk.LEVELS:
            for t in risk.TASKS:
                files = {
                    m: root
                    / "dev"
                    / "17"
                    / t
                    / str(l)
                    / ("shared" if m in risk.BASE else f"r{rev}")
                    / m
                    / "scores.json"
                    for m in risk.METHODS
                }
                if not all(p.exists() for p in files.values()):
                    continue
                scores = {m: read(p) for m, p in files.items()}
                rows.append(dict(revision=rev, task=t, level=l, scores=scores))
                for m, d in scores.items():
                    lines.append(
                        f"| {rev} | {t} | {l} | {m} | {d['cvar5']:.5f} | {d['clean_return']:.5f} | {d['episode_cost']:.4f} | {d['gate_rate']:.2%} |"
                    )
    if not rows:
        return
    old = len(read(file)["cells"]) if file.exists() else 0
    if (
        watching
        and not (root / "result.json").exists()
        and len(rows) // 3 <= old // 3
        and not (root / "pending").exists()
    ):
        return
    (root / "pending").touch()
    write(file, dict(key=root.name, seed=17, split="dev", cells=rows))
    text = out / "README.md"
    text.write_text("\n\n".join(lines[:2]) + "\n\n" + "\n".join(lines[2:]) + "\n")
    print(
        push(
            [file, text],
            f"results(v3): record {len(rows)} complete matched safety development cells",
        ),
        flush=True,
    )

    (root / "pending").unlink(missing_ok=True)


if __name__ == "__main__":
    if "--watch" in sys.argv:
        root = directory("03")
        while True:
            try:
                done = (root / "result.json").exists()
                snapshot(True)
                if done:
                    break
            except Exception:
                traceback.print_exc()
            time.sleep(90)
    else:
        snapshot()
