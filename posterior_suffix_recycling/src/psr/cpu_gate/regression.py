"""Nonzero-update resume regression with the official two_walls environment."""

import numpy as np
import torch
from .learn import run
from .posterior import INITIAL


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def execute():
    kernel = INITIAL[0]
    args = ("T2", kernel.name, kernel, 1e-4, 31001, "regression", 768)
    partial = run(*args, stop_updates=1, tag="-optimized-resume")
    checkpoint = torch.load(partial["checkpoint"], weights_only=False)
    assert partial["status"] == "PAUSED_AT_UPDATE" and 0 < partial["steps"] < 768
    assert checkpoint["adam"]["state"] and checkpoint["critic_adam"]["state"]
    resumed = run(*args, tag="-optimized-resume")
    continuous = run(*args, tag="-optimized-continuous")
    a, b = [
        torch.load(row["checkpoint"], weights_only=False)
        for row in (resumed, continuous)
    ]
    checks = {
        key: equal(a[key], b[key])
        for key in [
            "actor",
            "critic",
            "adam",
            "critic_adam",
            "rng",
            "env",
            "steps",
            "actions",
        ]
    }
    snapshots = [r["old_policy_sha256"] for r in a["diagnostics"]]
    bindings = [r["rollout_id"] for r in a["diagnostics"]]
    assert len(set(snapshots)) == len(snapshots) > 1 and len(set(bindings)) == len(
        bindings
    )
    first = a["diagnostics"][0]
    assert (
        first["optimizer_steps"] >= 4
        and first["later_minibatch_max_abs_log_ratio"] > 1e-6
    )
    assert all(checks.values()), checks
    return dict(
        status="PASS",
        checkpoint_step=partial["steps"],
        final_steps=resumed["steps"],
        first_rollout_updates=first["optimizer_steps"],
        later_minibatch_max_abs_log_ratio=first["later_minibatch_max_abs_log_ratio"],
        snapshots=snapshots,
        compared=checks,
    )
