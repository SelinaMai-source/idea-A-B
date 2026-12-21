"""Check the same subsets with the supplied reference solutions on a clean host."""

from concurrent.futures import ThreadPoolExecutor

from .data import HUMANEVAL, MBPP, _records, load_humaneval, split_mbpp
from .infer import HOME, save
from .sandbox import run_tests


def check():
    splits = split_mbpp(17, 10)
    panels = {
        "MBPP": splits[0][0] + [t for _, ts in splits for t in ts],
        "HumanEval": load_humaneval(),
    }
    solutions = {f"MBPP/{r['task_id']}": r["code"] for r in _records(MBPP)}
    solutions.update(
        {
            r["task_id"]: r["prompt"] + r["canonical_solution"]
            for r in _records(HUMANEVAL)
        }
    )

    def apply(task):
        return run_tests(solutions[task["id"]], task["tests"], timeout=3.0)

    audit = {}
    for name, group in panels.items():
        with ThreadPoolExecutor(max_workers=4) as pool:
            failures = {
                t["id"]: v["status"]
                for t, v in zip(group, pool.map(apply, group), strict=True)
                if not v["passed"]
            }
        audit[name] = {"failed": failures, "passed": len(group) - len(failures)}
    if any(v["failed"] for v in audit.values()):
        raise RuntimeError(audit)
    save(HOME / "logs/sandbox-audit.json", audit)
    return audit


if __name__ == "__main__":
    print(check())
