"""Training cache and live T2 resumption regressions."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from psr.cpu_gate.common import TERMINAL, digest
from psr.cpu_gate.learn import build
from psr.cpu_gate.regression import equal
from psr.utils import json_write

from .runner import C, OUT, Run, fingerprint, read_valid, run


def execute():
    with TemporaryDirectory(prefix="psr-v2-regression-") as temporary:
        root = Path(temporary)
        spec = Run("T2", "global_1", 32001, 0.0003, "constant", "regression", "B", 2048)
        partial = run(
            spec, stop_updates=1, durable_root=root, checkpoint_root=root / "resume"
        )
        assert partial["status"] == "INCOMPLETE" and partial["updates"] == 1
        result = run(spec, durable_root=root, checkpoint_root=root / "resume")
        dest = root / "runs" / f"{result['id']}.json"
        dest.unlink()
        continuous = run(spec, durable_root=root, checkpoint_root=root / "continuous")
        saved, control = [
            torch.load(root / folder / f"{row['id']}.pt", weights_only=False)
            for row, folder in [(result, "resume"), (continuous, "continuous")]
        ]
        checks = {
            k: equal(saved[k], control[k])
            for k in [
                "actor",
                "critic",
                "optimizer",
                "value_optimizer",
                "rng",
                "environment",
                "steps",
            ]
        }
        assert all(checks.values())
        assert saved["optimizer"]["state"] and saved["value_optimizer"]["state"]
        assert partial["optimizer_steps"] >= 4
        assert partial["diagnostics"]["later_minibatch_max_abs_log_ratio"][0] > 1e-6
        assert result["interactions"] == result["primitive_steps"] == spec.budget
        start = perf_counter()
        cached = run(spec, durable_root=root, checkpoint_root=root / "continuous")
        reuse = perf_counter() - start
        assert cached == continuous
        net, critic, bc = build(spec.task, spec.method, spec.seed)
        altered = [
            ("schedule", replace(spec, schedule="linear"), {}),
            ("method", replace(spec, method=TERMINAL), {}),
            ("M", replace(spec, component={"kind": "pool", "M": 8}), {}),
            ("K", replace(spec, K=4), {}),
            ("evaluation_seed", replace(spec, eval_seed=spec.eval_seed + 1), {}),
            ("source", spec, {"source": "other-source"}),
            ("protocol", spec, {"protocol": dict(C, epochs=3)}),
        ]
        rejected = {}
        for name, candidate, overrides in altered:
            other = digest(fingerprint(candidate, net, critic, bc, **overrides))
            assert other != result["fingerprint"]
            try:
                read_valid(dest, other)
            except ValueError:
                rejected[name] = True
            else:
                raise AssertionError(f"{name} reused a completed run")
        completed = dict(
            status="PASS",
            bitwise_resume=checks,
            partial_updates=partial["updates"],
            partial_optimizer_steps=partial["optimizer_steps"],
            later_minibatch_max_abs_log_ratio=partial["diagnostics"][
                "later_minibatch_max_abs_log_ratio"
            ][0],
            primitive_steps=result["primitive_steps"],
            completed_reuse_seconds=reuse,
            training_uncached_seconds=continuous["training_seconds"],
            mismatched_completed_rejected=rejected,
        )
        json_write(OUT / "cache_regression.json", completed)
        return completed
