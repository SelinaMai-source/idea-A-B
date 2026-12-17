"""Export and reconcile completed Overcooked development episodes without model files."""

import csv
import json

import numpy as np

from realv2.core import LAB, ROOT, digest, read
from realv2.panel.common import Job
from realv2.panel.cook import BASELINES, HUMANS, LAYOUTS


def main():
    report = read(LAB / "runs/04/development.json")
    if "config" in report:
        from realv2.audit_reports import check

        if not check("04_BASC"):
            raise RuntimeError("Waiting for BASC exports")
        return
    key = digest(json.dumps(report["sources"], sort_keys=True))[:16]
    dest = ROOT / "reports/v2/basc_dev_episodes.csv"
    tmp = dest.with_suffix(".partial")
    count = 0
    with tmp.open("w", newline="") as f:
        output = csv.writer(f, lineterminator="\n")
        output.writerow(
            [
                "source_key",
                "revision",
                "removed",
                "method",
                "seed",
                "layout",
                "partner",
                "rho",
                "trial",
                "robot_seat",
                "episode_seed",
                "sparse_reward",
                "soups",
                "drift",
            ]
        )
        for trial in report["dev"]:
            rev = trial["revision"]
            removed = tuple(trial["removed"])
            for method, byseed in trial["seeds"].items():
                # Each unchanged baseline uses the first round's paired episodes.
                if method in BASELINES and rev > 0:
                    if byseed != report["dev"][0]["seeds"][method]:
                        raise ValueError(method)
                    continue
                for s, metrics in byseed.items():
                    job = Job("04", "dev", int(s), rev, removed, key)
                    for layout in LAYOUTS:
                        rows = []
                        for human in HUMANS:
                            for rho in (0.2, 0.8):
                                for i in range(2):
                                    label = f"{layout}/{human}-{rho}-{i}"
                                    row = read(job.folder / method / (label + ".json"))
                                    rows.append(row)
                                    output.writerow(
                                        [
                                            key,
                                            rev,
                                            "+".join(removed) or "none",
                                            method,
                                            s,
                                            layout,
                                            human,
                                            rho,
                                            i,
                                            i % 2,
                                            job.rng(label),
                                            row["reward"],
                                            row["soups"],
                                            row["drift"],
                                        ]
                                    )
                                    count += 1
                        for k in ["reward", "soups", "drift"]:
                            if not np.isclose(
                                np.mean([r[k] for r in rows]),
                                metrics[f"{layout}/{k}"],
                                rtol=0,
                                atol=1e-10,
                            ):
                                raise ValueError((s, layout, k))
    tmp.replace(dest)
    print("Verified", count, "unique dev records across", len(report["dev"]), "panels")


if __name__ == "__main__":
    main()
