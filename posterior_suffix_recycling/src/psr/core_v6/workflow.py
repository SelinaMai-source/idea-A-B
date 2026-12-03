from .common import C, OUT, check_time, read, start_run, write


def do_oracle(run_id, deadline):
    from .sampling import exact_checks
    from .oracle import run_oracle

    write("exact_math.json", {"run_id": run_id, **exact_checks()})
    return run_oracle(run_id, deadline)


def gpu(run_id, deadline):
    import torch

    path = OUT / "oracle_gate.json"
    gate = read("oracle_gate.json") if path.exists() else {}
    candidates = [
        name
        for name, val in gate.get("gate", {}).items()
        if val["verdict"] == "PROCEED"
    ]
    available = torch.cuda.is_available()
    result = {
        "run_id": run_id,
        "cuda_available": available,
        "passing_oracle_candidates": candidates,
        "status": "GPU_NOT_RUN",
        "reason": "CUDA unavailable" if not available else "No oracle candidate passed",
    }
    if available and candidates:
        if torch.cuda.device_count() != 1:
            raise ValueError("Expose exactly one CUDA device")
        from .calibration import profile

        check_time(deadline)
        profile(run_id, deadline, "cuda")
        result.update(
            status="GPU_PROFILE_ONLY",
            reason="A robot-specific low-rank estimator and perturbation validation are required before experimentation",
        )
    write("gpu_status.json", result)
    print(f"{result['status']}: {result['reason']}", flush=True)


def workflow(stage, deadline, seconds):
    if stage == "summarize":
        from .summarize import summarize

        summarize()
        return
    from .libero import input_paths
    from .calibration import calibrate, profile
    from .decision import decision_checks
    from .compare import compare

    run_id = start_run(
        stage, seconds, input_paths() if stage in ("cpu", "compare", "gpu") else None
    )
    try:
        if stage == "oracle":
            do_oracle(run_id, deadline)
        elif stage == "decisions":
            decision_checks(run_id)
        elif stage == "compare":
            compare(run_id, deadline)
        elif stage == "gpu":
            gpu(run_id, deadline)
        elif stage == "cpu":
            profile(run_id, deadline, "cpu")
            write(
                "execution_order.json",
                {
                    "run_id": run_id,
                    "order": [
                        "profile",
                        "decision_rules_and_exact_math",
                        "calibration",
                        "oracle",
                        "r0_comparison",
                    ],
                    "cpu_cap_s": seconds,
                    "r0_equal_method_cap_s": C["r0_method_budget_s"],
                },
            )
            decision_checks(run_id)
            from .sampling import exact_checks

            write("exact_math.json", {"run_id": run_id, **exact_checks()})
            calibrate(run_id, deadline)
            do_oracle(run_id, deadline)
            compare(run_id, deadline)
    except TimeoutError as exc:
        write(f"{run_id}_timeout.json", {"run_id": run_id, "reason": str(exc)})
    except Exception as exc:
        write(
            f"{run_id}_failure.json",
            {"run_id": run_id, "reason": str(exc), "exception": type(exc).__name__},
        )
        raise
