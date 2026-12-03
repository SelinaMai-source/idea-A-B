"""Audit historical claims directly from v5 outputs and Git's stored blobs."""

import hashlib
import json
import subprocess

import numpy as np

from psr.core_v5.common import C as V5
from psr.core_v5.selection import exponential_weights
from psr.utils import ROOT, sha256

from .common import OUT, write


def reachable_blob_recovery(wanted):
    if not wanted:
        return {}, 0
    rows = subprocess.check_output(
        ["git", "cat-file", "--batch-all-objects", "--batch-check"], cwd=ROOT, text=True
    )
    candidates = [
        row.split()[0]
        for row in rows.splitlines()
        if row.split()[1] == "blob" and int(row.split()[2]) <= 512 * 1024
    ]
    recovered = {}
    # Consume Git's packetized output one object at a time to avoid buffering
    # all historical experiment blobs at once.
    with subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as run:
        for oid in candidates:
            run.stdin.write(oid.encode() + b"\n")
            run.stdin.flush()
            header = run.stdout.readline().split()
            size = int(header[2])
            data = run.stdout.read(size)
            run.stdout.read(1)
            key = hashlib.sha256(data).hexdigest()
            if key in wanted and key not in recovered:
                dst = OUT / "provenance/core_v5_recovered" / (key + ".source")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
                recovered[key] = {"git_blob": oid, "file": str(dst.relative_to(ROOT))}
                if wanted <= recovered.keys():
                    break
        run.stdin.close()
        assert run.wait() == 0
    return recovered, len(candidates)


def collect():
    records = ROOT / "results/core_v5"
    mech_file = records / "mechanism_cpu_libero_goal.json"
    mech = json.loads(mech_file.read_text())
    m = mech["mechanism"]
    aioli = exponential_weights(
        np.full(3, 1 / 3),
        np.asarray(m["aioli"]["response"]).mean(axis=0),
        V5["adapted_aioli_step"],
    )
    dmil = np.zeros(3)
    keep = m["datamil"]["selected_groups"]
    dmil[keep] = 1 / len(keep)

    def find(w):
        return [
            r["success_rate"]
            for r in m["arms"]
            if np.allclose(w, r["mixture"], atol=1e-12, rtol=0)
        ]

    files = {}
    wanted = set()
    for path in sorted(records.glob("*.json")):
        raw = json.loads(path.read_text())
        if "source_sha256" not in raw:
            continue
        mismatches = {}
        hashes = raw["source_sha256"]
        for filename, expected in hashes.items():
            f = ROOT / filename
            current = sha256(f) if f.exists() else None
            if current != expected:
                mismatches[filename] = {
                    "archived_sha256": expected,
                    "head_sha256": current,
                }
                wanted.add(expected)
        files[path.name] = {
            "mismatch": mismatches,
            "unchanged_files": len(hashes) - len(mismatches),
        }
    restored, scanned = reachable_blob_recovery(wanted)
    a = json.loads((records / "anchor_cpu_libero_goal.json").read_text())
    gpu = json.loads((records / "RESOURCE_PROFILE_cuda.json").read_text())
    out = {
        "source_records": files,
        "unique_historical_missing_hashes": sorted(wanted - restored.keys()),
        "exact_historical_sources_recovered": restored,
        "git_blobs_considered": scanned,
        "open_source_provenance": not wanted <= restored.keys(),
        "training_seeds": sorted({r["seed"] for r in a["measurements"]}),
        "tasks": list(a["measurements"][0]["task_success"]),
        "anchor_checkpoints_actually_evaluated": [
            row["step"] for row in a["measurements"]
        ],
        "observed_best": max(r["success_rate"] for r in m["arms"]),
        "uniform_success": find([1 / 3] * 3)[0],
        "actual_datamil_weights": dmil.tolist(),
        "actual_datamil_matched_success": find(dmil),
        "actual_aioli_weights": aioli.tolist(),
        "actual_aioli_matched_success": find(aioli),
        "evaluated_r0_methods": len(mech["methods"]),
        "gpu": gpu["status"],
        "paid_probe_ratio": m["charged_seconds"]["probe_rollout_including_reset"]
        / m["seconds"],
        "observations": "15 proprioceptive coordinates plus task ID",
        "training_history": "16-step windows from zero hidden; continuous recurrent state at inference",
    }
    write("audit_core_v5_raw.json", out)
    return out


if __name__ == "__main__":
    collect()
