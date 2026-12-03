"""Historical-seed, matched-information attribution for the archived R3 bundle."""

import csv
import json
from statistics import mean
from time import perf_counter

from psr.cpu_gate.report import compare, holm
from psr.core_v4.bundle_replay import Learner
from psr.core_v4.common import C as OLD, Run
from psr.core_v4.runner import auc

from .common import OUT, ROOT, write


def quality_representatives(curves, groups):
    # Explicitly select the lowest group id when probe scores tie.
    return [
        max(group, key=lambda i: (sum(curves[i].values()), -i))
        for group in groups
        if group
    ]


class QualityBalanced(Learner):
    def selection(self, n):
        curves, _ = self.clone_and_probe()
        chosen = quality_representatives(curves, self.coverage())
        if not chosen:
            raise ValueError("No observed stages in the historical pool")
        schedule = [chosen[i % len(chosen)] for i in range(n)]
        self.logs.append(
            dict(
                round=self.round_index,
                selected=chosen,
                curves=curves,
                schedule=schedule,
            )
        )
        return schedule


def trajectory(spec, model_class):
    machine = model_class(spec)
    start = perf_counter()
    curve = [{"cost": 0, **machine.observe()}]
    used = 0
    while used < spec.budget:
        cost, _ = machine.update(spec.budget - used)
        if not cost:
            break
        used += cost
        interval = spec.budget / OLD["evaluation_bins"]
        if int(used / interval) > int(curve[-1]["cost"] / interval):
            curve.append({"cost": used, **machine.observe()})
    if curve[-1]["cost"] != used:
        curve.append({"cost": used, **machine.observe()})
    return dict(
        auc=auc(curve, 0, spec.budget),
        final_success=curve[-1]["success"],
        curve=curve,
        counts=machine.counts,
        cost=used,
        wall_seconds=perf_counter() - start,
        pool=machine.initialization,
    )


def execute():
    old_root = ROOT / "results/core_v4"
    heldout = json.loads((old_root / "confirmation_lock.json").read_text())
    expected = {
        "unseen_recovery": [0.66159752, 0.86132813, 0.70053745, 0.90546875],
        "unseen_shift": [0.46587689, 0.71484375, 0.56173087, 0.80429688],
    }
    archived = {}
    for p in (old_root / "runs").glob("bundle_replay-confirm-*-bundle-*.json"):
        row = json.loads(p.read_text())
        cfg = row["config"]
        archived[cfg["scene"], cfg["seed"]] = row
    cases = []
    stats = []
    for scene in expected:
        scene_cases = []
        for cfg in heldout["matrix"]["confirm"]:
            if (cfg["route"], cfg["scene"], cfg["method"]) != (
                "bundle_replay",
                scene,
                "bundle",
            ):
                continue
            spec = Run(**cfg)
            result = trajectory(spec, QualityBalanced)
            old = archived[scene, spec.seed]
            assert spec.seed in range(95001, 95011)
            assert result["pool"] == old["metadata"]["initialization"]
            assert result["cost"] == old["cost"]
            for name in ("updates", "clone_updates", "probe_steps", "resets"):
                assert result["counts"][name] == old["cost_breakdown"][name]
            scene_cases.append(
                dict(
                    scene=scene,
                    seed=spec.seed,
                    method="quality_balanced",
                    stage="EXPLORATORY",
                    config=cfg | {"method": "quality_balanced"},
                    bundle_id=old["id"],
                    bundle_auc=old["auc"],
                    bundle_final_success=old["final_success"],
                    **result,
                )
            )
        assert len(scene_cases) == 10
        cases.extend(scene_cases)
        for key in ("auc", "final_success"):
            one = [r[key] for r in scene_cases]
            other = [r["bundle_" + key] for r in scene_cases]
            differences = [a - b for a, b in zip(one, other)]
            stats.append(
                dict(
                    scene=scene,
                    metric=key,
                    stage="EXPLORATORY",
                    new_mean=mean(one),
                    old_mean=mean(other),
                    wins=sum(x > 0 for x in differences),
                    diffs=differences,
                    **compare(differences),
                )
            )
    holm(stats)
    write(
        "quality_balanced.json",
        {"comparisons": stats, "reference_approximate_means": expected, "runs": cases},
    )
    columns = (
        "scene",
        "seed",
        "method",
        "stage",
        "auc",
        "final_success",
        "bundle_auc",
        "bundle_final_success",
        "cost",
        "wall_seconds",
    )
    with (OUT / "quality_balanced.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=columns, lineterminator="\n", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(cases)
    return stats
