import argparse
from time import monotonic

import torch

from .common import C, write
from .experiment import run_anchor, runtime


def main():
    parser = argparse.ArgumentParser(description="Core v5 finite-update data selection")
    parser.add_argument(
        "stage",
        choices=(
            "prepare",
            "attribution",
            "cpu",
            "cpu-profile",
            "cpu-mechanism",
            "verify",
            "summarize",
            "gpu",
        ),
    )
    parser.add_argument(
        "--backend", choices=("libero_goal", "robomimic"), default=C["backend"]
    )
    parser.add_argument(
        "--profile-only", action="store_true", help="Run CUDA profiling and exit"
    )
    args = parser.parse_args()
    if args.profile_only and args.stage != "gpu":
        parser.error("--profile-only is a CUDA stage option")
    if args.stage == "prepare":
        from .prepare import prepare

        prepare()
    elif args.stage == "attribution":
        from .attribution import execute as attribution

        attribution()
    elif args.stage in ("cpu", "cpu-profile"):
        run_anchor(args.backend, "cpu", profile_only=args.stage == "cpu-profile")
    elif args.stage == "cpu-mechanism":
        from .pilot import run_pilot

        run_pilot(args.backend, "cpu", mechanism_only=True)
    elif args.stage == "summarize":
        from .summarize import summarize

        summarize()
    elif args.stage == "verify":
        from .verification import run_verification

        run_verification(args.backend)
    else:
        env = runtime()
        if not env["cuda_available"]:
            write(
                "RESOURCE_PROFILE_cuda.json",
                {
                    "status": "GPU_NOT_RUN",
                    "runtime": env,
                    "reason": "torch.cuda.is_available() is false",
                },
            )
            print("GPU_NOT_RUN: no available CUDA device")
            return
        if torch.cuda.device_count() != 1:
            parser.error("Expose exactly one device via CUDA_VISIBLE_DEVICES")
        if args.backend != "libero_goal" and not args.profile_only:
            parser.error(
                "The costed research pilot requires the three LIBERO-Goal tasks"
            )
        torch.use_deterministic_algorithms(True)
        deadline = monotonic() + C["cuda_cap_seconds"]
        try:
            run_anchor(
                args.backend, "cuda", profile_only=args.profile_only, deadline=deadline
            )
            if not args.profile_only:
                from .pilot import run_pilot

                run_pilot(args.backend, "cuda", deadline=deadline)
        except TimeoutError as exc:
            write(
                "gpu_budget_stop.json",
                {"status": "BUDGET_UNDERPOWERED", "reason": str(exc)},
            )


if __name__ == "__main__":
    main()
