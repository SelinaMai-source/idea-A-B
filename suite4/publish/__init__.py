"""Queue policy for the final v4 handoff.

The active 15 worker has already loaded suite4/publish.py and fingerprints
all top-level suite4 modules again before writing its result. Keep that
implementation byte-for-byte intact. This package handles the next CLI call
from the already parsed shell loop, including clean restarts of the queue.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from ..core import BASE, DIRS, ROOT, hashfile, read, write
from ..handoff import git, push, require

_spec = spec_from_file_location(
    "suite4._v4_reports", Path(__file__).resolve().parents[1] / "publish.py"
)
_reports = module_from_spec(_spec)
_spec.loader.exec_module(_reports)
# Local report iteration only. Keep the supervisor's predecessor checks intact.
_reports.DIRS = {k: v for k, v in DIRS.items() if k != "08"}
NEXT_STAGES = ("03", "11", "05", "10")
SKIP = ROOT / DIRS["08"] / "results" / "skipped_v4.json"


def __getattr__(name):
    return getattr(_reports, name)


def skip_record():
    item = read(BASE / "runs/15/published.json")
    measurement = ROOT / DIRS["15"] / "results/metrics_v4.json"
    if item["sha256"] != hashfile(measurement):
        raise ValueError("15 measurement changed")
    git("merge-base", "--is-ancestor", item["commit"], "HEAD")
    if git("hash-object", str(measurement)) != git(
        "rev-parse", item["commit"] + ":15_MICRO_SKILL_RSI/results/metrics_v4.json"
    ):
        raise ValueError("15 has no matching publication")
    if (BASE / "runs/08/published.json").exists() or (
        SKIP.parent / "metrics_v4.json"
    ).exists():
        raise ValueError("unexpected 08 result")
    return {
        "stage": "08",
        "version": "v4",
        "status": "skipped",
        "test_locked": True,
        "reason": "Queue reprioritized after the final v4 study. No v4 trials were run for 08.",
        "after": "15",
        "after_commit": item["commit"],
        "after_sha256": item["sha256"],
        "retired": ["12", "13", "14"],
        "next_branch": "12.12_v5",
        "next": list(NEXT_STAGES),
    }


def publish(stage):
    if stage not in ("08", "summary"):
        return _reports.publish(stage)
    # Both invocations must be made by the supervisor holding both locks.
    # The last measured predecessor of both commands is study 15.
    require("08")
    entry = skip_record()
    if stage == "08":
        print(
            "08 skipped by request after published 15. No model or data loaded.",
            flush=True,
        )
        write(SKIP, entry)
        p = ROOT / "PROVENANCE_v4.md"
        note = "## Final v4 handoff after 15"
        if note not in p.read_text():
            p.write_text(
                p.read_text().rstrip()
                + "\n\n"
                + note
                + "\n\n"
                + "Studies 12, 13 and 14 are retired with their results preserved. "
                "[Study 08 was skipped](08_DR_CR/results/skipped_v4.json) by request. "
                "The earlier v3 pause remains in force. The v4 summary covers eight measured studies. "
                "After release the v5 queue runs " + " → ".join(NEXT_STAGES) + ".\n"
            )
        return push(
            [SKIP, p], "chore(v4): record 08 skip after 15 and retire 12 through 14"
        )
    if read(SKIP) != entry or git("hash-object", str(SKIP)) != git(
        "rev-parse", "HEAD:08_DR_CR/results/skipped_v4.json"
    ):
        raise ValueError("missing committed queue decision")
    return _reports.summary()
