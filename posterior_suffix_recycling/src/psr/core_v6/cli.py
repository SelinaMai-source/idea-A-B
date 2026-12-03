import argparse
from time import monotonic

from .common import C, start_run, write


def main():
    parser = argparse.ArgumentParser(description="Core v6 bounded research runner")
    parser.add_argument(
        "stage",
        choices=(
            "cpu",
            "profile",
            "calibrate",
            "oracle",
            "decisions",
            "compare",
            "gpu",
            "summarize",
        ),
    )
    parser.add_argument("--budget-s", type=float)
    args = parser.parse_args()
    default = C["gpu_cap_s" if args.stage == "gpu" else "cpu_cap_s"]
    seconds = args.budget_s if args.budget_s is not None else default
    if not (0 < seconds <= default):
        parser.error(f"--budget-s must lie in (0, {default}]")
    deadline = monotonic() + seconds
    if args.stage in ("calibrate", "profile"):
        from .calibration import calibrate, profile
        from .libero import input_paths

        run_id = start_run(args.stage, seconds, input_paths())
        try:
            (profile if args.stage == "profile" else calibrate)(run_id, deadline, "cpu")
        except TimeoutError as exc:
            write(f"{run_id}_timeout.json", {"run_id": run_id, "reason": str(exc)})
        except Exception as exc:
            write(
                f"{run_id}_failure.json",
                {"run_id": run_id, "exception": type(exc).__name__, "reason": str(exc)},
            )
            raise
    else:
        from .workflow import workflow

        workflow(args.stage, deadline, seconds)


if __name__ == "__main__":
    main()
