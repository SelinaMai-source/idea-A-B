"""Real Can engineering checks, 2-step BC initialization; excluded from main/pilot.
Each method executes 16 primitive training actions and real PPO updates. No method
performance inference is valid at this budget/initialization. Terminal-only also
checks uninterrupted versus resumed execution from a safe zero-step checkpoint.
"""

import json
import time
import os
import torch
from psr.utils import ROOT, json_write
from psr.cli import configs
from psr.training.runner import train


def main():
    rows = []
    attempt = os.environ.get("PSR_SMOKE_ATTEMPT", "1")
    for base in configs("pilot"):
        c = {
            **base,
            "stage": "engineering_smoke",
            "seed": 199,
            "primitive_steps": 16,
            "rollout_decisions": 4,
            "microbatch": 8,
            "ppo_epochs": 1,
            "eval_interval": 8,
            "eval_episodes": 1,
            "initial_final_episodes": 1,
            "run_id": "engineering_can_" + base["method"] + "_attempt" + attempt,
        }
        start = time.perf_counter()
        try:
            if c["method"] == "terminal_only_exact":
                interrupted = train(c, device="cpu", max_wall_seconds=0)
                assert (
                    interrupted["status"] == "CHECKPOINTED"
                    and interrupted["primitive_env_steps"] == 0
                )
                result = train(c, device="cpu", resume=True)
                checkpoint = torch.load(
                    ROOT / "checkpoints" / c["run_id"] / "latest.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                other = {**c, "run_id": c["run_id"] + "_continuous"}
                train(other, device="cpu")
                continuous = torch.load(
                    ROOT / "checkpoints" / other["run_id"] / "latest.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                error = max(
                    (checkpoint["policy"][k] - continuous["policy"][k])
                    .abs()
                    .max()
                    .item()
                    for k in checkpoint["policy"]
                )
                assert error < 1e-6, f"Resume actor mismatch: {error}"
            else:
                result = train(c, device="cpu")
                error = None
            rows.append(
                {
                    "method": c["method"],
                    "status": result,
                    "wall_seconds": time.perf_counter() - start,
                    "resumed_vs_continuous_actor_max_abs": error,
                    "note": "Engineering only: real Can environment, 2-step BC initialization, no benchmark claims",
                }
            )
        except Exception as e:
            rows.append(
                {
                    "method": c["method"],
                    "error": repr(e),
                    "wall_seconds": time.perf_counter() - start,
                }
            )
            json_write(ROOT / "results/runner_smoke.json", rows)
            raise
        json_write(ROOT / "results/runner_smoke.json", rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
