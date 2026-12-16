"""Official LOLA exact update on the original IPD, Table 3, 50 runs."""

import json
import os
import statistics
import subprocess
from .long import BASE, ROOT, save

REPO = BASE / "repos/lola-code"
COMMIT = "0e8b13e480d6483007549ddf1f660c2f45460fda"


def run():
    if (
        subprocess.check_output(
            ["git", "-C", REPO, "rev-parse", "HEAD"], text=True
        ).strip()
        != COMMIT
    ):
        raise ValueError("LOLA revision")
    subprocess.run(
        ["git", "-C", REPO, "diff", "--exit-code", "HEAD", "--", "scripts", "lola"],
        check=True,
    )
    root = BASE / "artifacts/lola"
    file = root / "logs/IPD/seed-0/progress.json"
    root.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        PYTHONPATH=f"{BASE}/envs/oldgym:{BASE}/envs/tf37:{BASE}/envs/tfsupport:{REPO}",
        CUDA_VISIBLE_DEVICES="",
        TF_NUM_INTRAOP_THREADS="2",
        TF_NUM_INTEROP_THREADS="2",
    )
    cmd = [
        str(BASE / "envs/py37/bin/python"),
        str(REPO / "scripts/run_lola.py"),
        "--exp_name",
        "IPD",
        "--exact",
        "--lola",
        "--trials",
        "1",
        "--num_episodes",
        "50",
        "--trace_length",
        "200",
    ]
    if not file.exists():
        subprocess.run(cmd, cwd=root, env=env, check=True)
    rows = [json.loads(x) for x in file.read_text().splitlines()]
    if [r["episode"] for r in rows] != list(range(1, 51)):
        raise ValueError(
            "Incomplete official IPD runs, inspect the partial log before restarting"
        )
    rewards = [(r["ret1"] + r["ret2"]) / 2 for r in rows]
    report = dict(
        source=COMMIT,
        command=cmd,
        mean=statistics.mean(rewards),
        sample_std=statistics.stdev(rewards),
        target=-1.06,
        spread=0.19,
        rows=rows,
        seed=None,
        runtime="Python 3.7 / TensorFlow 1.15.5 CPU / gym 0.10.9",
    )
    save(ROOT / "reproduction/lola.json", report)
    print(report["mean"], report["sample_std"])


if __name__ == "__main__":
    run()
