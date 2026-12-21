"""ADAS seed archive. Precompute its fit-only calls under the shared greedy executor."""

from . import math_adapter
from .data import load_fit
from .infer import CODE, HOME, digest, request, save

REVIEW = "Review for logical and signature errors. "
if math_adapter.ACTIVE:
    CODE = math_adapter.INSTRUCTION
    REVIEW = "Review for logical and mathematical errors. "

FIRST = (
    math_adapter.FIRST
    if math_adapter.ACTIVE
    else {
        "CoT": ["Reason briefly about edge cases, then write the implementation."],
        "SelfConsistency": [
            "Solve independently with an explicit invariant.",
            "Solve independently using a minimal algorithm.",
            "Check corner cases before implementing.",
        ],
        "SelfRefine": ["Produce a concise first implementation."],
        "Debate": [
            "Act as a Python algorithms specialist.",
            "Act as a skeptical test engineer and provide a solution.",
        ],
        "StepBack": ["Abstract the problem to its essential algorithm before coding."],
        "QualityDiversity": [
            "Consider a simple solution.",
            "Consider a solution based on a different data structure.",
        ],
        "RoleAssignment": [
            "Specify the most appropriate programming specialist in one sentence."
        ],
    }
)


def calls(name):
    return [
        ((p + "\n" + CODE) if name != "RoleAssignment" else p) + "\n\n"
        for p in FIRST[name]
    ]


def seeds():
    programs = []
    for name in FIRST:
        lines = ["def solve(task):"]
        for i, pre in enumerate(calls(name)):
            lines.append(f"    a{i} = llm({pre!r} + task)")
        if name == "SelfRefine":
            lines.extend(
                [
                    f"    feedback = llm({REVIEW!r} + task + '\\n' + a0)",
                    f"    return llm({CODE!r} + task + '\\nDraft: ' + a0 + '\\nReview: ' + feedback)",
                ]
            )
        elif name == "RoleAssignment":
            lines.append(f"    return llm(a0 + '\\n' + {CODE!r} + task)")
        elif len(calls(name)) > 1:
            if name == "SelfConsistency":
                lines += [
                    "    if a0 == a1 or a0 == a2: return a0",
                    "    if a1 == a2: return a1",
                ]
            join = " + '\\n' + ".join(f"a{i}" for i in range(len(calls(name))))
            lines.append(
                f"    return llm('Reconcile these independent drafts. ' + {CODE!r} + task + '\\n' + {join})"
            )
        else:
            lines.append("    return a0")
        programs.append(
            {
                "code": "\n".join(lines) + "\n",
                "parent": None,
                "description": name,
                "optimizer_tokens": 0,
                "optimizer_seconds": 0.0,
                "valid": True,
            }
        )
    return programs


def prefetch(seed=17):
    tasks = load_fit(seed)
    for name in FIRST:
        for pre in calls(name):
            prompts = [pre + t["prompt"] for t in tasks]
            outputs = request(prompts, limit=384, seed=seed)
            for p, o in zip(prompts, outputs, strict=True):
                save(HOME / "runs" / str(seed) / "prefix" / f"{digest(p)}.json", o)
            print(name, len(outputs), flush=True)


if __name__ == "__main__":
    prefetch()
