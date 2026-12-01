"""Preserve the complete timed event logs locally and publish selected replays."""

import csv
from hashlib import sha256

from psr.core_v4.common import OUT, ROOT, load, write

ARCHIVE = ROOT / "cache/core_v4/full_traces"


def main():
    execution = load(OUT / "execution.json")
    assert all(r["status"] == "COMPLETE" for r in execution.values())
    sample = {"optimized_dr", "one_step", "uniform_commit_dr"}
    rows = []
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for path in sorted((OUT / "runs").glob("interruption_probe-timed-*.json")):
        r = load(path)
        source = path.parent / r["trace"]["file"]
        saved = ARCHIVE / source.name
        actual = source if source.exists() else saved
        assert sha256(actual.read_bytes()).hexdigest() == r["trace"]["sha256"]
        s = r["config"]
        publish = s["seed"] == 95001 and s["method"] in sample
        bytes_ = actual.stat().st_size
        if not publish and actual == source:
            assert not saved.exists()
            source.replace(saved)
        rows.append(
            dict(
                id=r["id"],
                name=source.name,
                sha256=r["trace"]["sha256"],
                bytes=bytes_,
                published=publish,
            )
        )
    write(
        OUT / "trace_storage.json",
        {
            "archive_relative_to_project": "cache/core_v4/full_traces",
            "published_rule": "Timed R2 seed 95001 for optimized_dr, one_step and uniform_commit_dr",
            "timed_R2": rows,
            "total_archived_bytes": sum(r["bytes"] for r in rows if not r["published"]),
        },
    )
    with (OUT / "trace_storage.csv").open("w", newline="") as stream:
        dump = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        dump.writeheader()
        dump.writerows(rows)
    print(f"{len(rows)} timed R2 traces indexed, all exist locally")


if __name__ == "__main__":
    main()
