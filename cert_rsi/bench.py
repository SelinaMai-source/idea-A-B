"""Pick a benchmark once per client process. The GPU daemon is always shared."""

from pathlib import Path

from .infer import HOME, read
from .math_adapter import ACTIVE, INSTRUCTION

RESULTS = Path(__file__).resolve().parent / "results"
if ACTIVE:
    from .math_ood import load_math as blocks
    from .math_ood import load_math_ood as transfer

    WORK = HOME / "math"
    RESULTS = RESULTS / "confirmatory" / "math"
    LABELS = ("MATH fit", "MATH transfer")

    def fit_only(seed):
        return read(WORK / "runs" / str(seed) / "fit-tasks.json")
else:
    from .data import load_fit as fit_only
    from .data import load_humaneval as transfer
    from .data import split_mbpp as blocks

    WORK = HOME
    LABELS = ("MBPP fit", "HumanEval transfer")

__all__ = [
    "ACTIVE",
    "INSTRUCTION",
    "LABELS",
    "RESULTS",
    "WORK",
    "blocks",
    "fit_only",
    "transfer",
]
