"""Freeze the fixed-K dispatch correction and retain the superseded R2 runs."""

from hashlib import sha256
from time import time

from psr.core_v4.common import OUT, ROOT, digest, load, source, write


def main():
    held = load(OUT / "confirmation_lock.json")
    before = held["source"]
    after = source()
    assert after != before
    current = load(OUT / "execution.json")
    assert all(r["status"] == "COMPLETE" for r in current.values())
    marker = OUT / "dispatch_repair_lock.json"
    if marker.exists():
        record = load(marker)
        assert record["before"] == before and record["after"] == after
        assert record["confirmation_sha256"] == held["sha256"]
        print(record["sha256"])
        return
    archive = OUT / "superseded_fixed_dispatch"
    event_dir = ROOT / "cache/core_v4/superseded_fixed_dispatch"
    archive.mkdir(parents=True, exist_ok=True)
    event_dir.mkdir(parents=True, exist_ok=True)
    previous = []
    for phase in ("confirm", "timed"):
        planned = [
            s for s in held["matrix"][phase] if s["route"] == "interruption_probe"
        ]
        prefix = f"interruption_probe-{phase}-*.json"
        found = sorted([*(OUT / "runs").glob(prefix), *archive.glob(prefix)])
        assert len(planned) == len(found) == 80
        assert {digest(s) for s in planned} == {
            digest(load(p)["config"]) for p in found
        }
        for file in found:
            r = load(file)
            assert r["metadata"]["source"] == before and r["status"] == "COMPLETE"
            trace = OUT / "runs" / r["trace"]["file"]
            saved = event_dir / trace.name
            active = trace if trace.exists() else saved
            assert sha256(active.read_bytes()).hexdigest() == r["trace"]["sha256"]
            size = active.stat().st_size
            if active == trace:
                assert not saved.exists()
                trace.replace(saved)
            if file.parent != archive:
                file.replace(archive / file.name)
            previous.append(
                dict(
                    raw=file.name,
                    trace=trace.name,
                    sha256=r["trace"]["sha256"],
                    trace_bytes=size,
                )
            )
    write(
        archive / "event_index.json",
        dict(local_path="cache/core_v4/superseded_fixed_dispatch", files=previous),
    )
    write(archive / "execution_before_repair.json", current)
    lock = dict(
        before=before,
        after=after,
        confirmation_sha256=held["sha256"],
        frozen_unix=time(),
        route="interruption_probe",
        phases=["confirm", "timed"],
        original_records=len(previous),
        reason="Fixed-K is selected by the frozen fixed_k field. The previous best_fixed label incorrectly dispatched to one-step Q.",
        preservation="All 160 original R2 confirmation/timed trials retained. Correction re-runs the same 160 configurations and randomized time order.",
    )
    lock["sha256"] = digest(lock)
    write(marker, lock)
    print(lock["sha256"])


if __name__ == "__main__":
    main()
