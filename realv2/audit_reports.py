"""Audit published v2 artifacts against individual seeds and the recorded tree."""

import argparse
import hashlib
import subprocess

from PIL import Image

from .core import ROOT, SEEDS, read
from .panel.common import average
from .publish import SPEC, document
from .retire import NAMES


def check(name):
    stage = name[:2]
    out = ROOT / name / "results"
    metrics = out / "metrics_v2.json"
    if not metrics.exists():
        print(name, "pending")
        return False
    obj = read(metrics)
    series = read(out / "v2/series.json")
    if stage == "10" and "pretraining" in obj:
        import importlib

        if (
            hashlib.sha256(metrics.read_bytes()).hexdigest()
            not in (ROOT / "PROVENANCE_v2.md").read_text()
        ):
            raise ValueError("Missing LC digest")
        return importlib.import_module("10_LC_NBA.reporting").validate()
    tested = "test" in series
    if tested and ("freeze" not in series or series["dev"][-1]["failed"]):
        raise ValueError("Test access without positive dev gate")
    if not tested and (
        not series["dev"][-1]["failed"] or "locked" not in series["status"]
    ):
        raise ValueError("Missing negative decision")
    if stage == "04" and "config" in series:
        from .panel.basc_report import verify

        return verify(out, series)
    data = series["test"] if tested else series["dev"][-1]["seeds"]
    expected = (
        (17, 29)
        if stage == "10" and not tested
        else SEEDS[:3]
        if stage in ("10", "08")
        else SEEDS
    )
    if series.get("screen_protocol"):
        if not series["smoke"] or any(x["seed"] != SEEDS[0] for x in series["smoke"]):
            raise RuntimeError("Missing screen")
        if tested and series["smoke"][-1]["failed"]:
            raise ValueError("Smoke bypass")
        expected = SEEDS[:1] if series["smoke"][-1]["failed"] else SEEDS
    for k, rows in data.items():
        if (
            set(map(int, rows)) != set(expected)
            or average(rows.values()) != obj["means"][k]
        ):
            raise ValueError((name, k))
    if (
        data != obj["seeds"]
        or obj["status"] != series["status"]
        or obj["split"] != ("test" if tested else "dev")
    ):
        raise ValueError(name)
    if document(stage, obj) != (ROOT / name / "REPORT.md").read_text():
        raise ValueError("Report mismatch")
    for key in ["stress_test", "ablations"]:
        summary = read(out / f"{key}_v2.json")
        if summary["split"] != obj["split"] or SPEC[stage][0] not in summary["means"]:
            raise ValueError(key)
        for method, values in summary["means"].items():
            if any(obj["means"][method][m] != v for m, v in values.items()):
                raise ValueError(key)
    if (
        stage in ("08", "10")
        and not read(out / "qualitative_examples_v2.json")["examples"]
    ):
        raise ValueError("Missing examples")
    for role in ["main", "ablation", "stress"]:
        with Image.open(out / f"plot_{role}_v2.png") as f:
            if any(abs(d - 300) > 1 for d in f.info["dpi"]):
                raise ValueError(role)
            f.verify()
    if (
        hashlib.sha256(metrics.read_bytes()).hexdigest()
        not in (ROOT / "PROVENANCE_v2.md").read_text()
    ):
        raise ValueError("Missing digest")
    print(name, obj["status"], len(data), "methods")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    subprocess.run(
        ["git", "diff", "--exit-code", "e8ff701", "--", "10_LC_NBA/legacy_rank8"],
        cwd=ROOT,
        check=True,
    )
    results = [check(d) for d in NAMES]
    if args.complete and not all(results):
        raise SystemExit("Series incomplete")


if __name__ == "__main__":
    main()
