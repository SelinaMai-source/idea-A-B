from time import monotonic

import numpy as np
import pytest

from psr.core_v4 import checks, runner
from psr.core_v4.bundle_replay import Learner
from psr.core_v4.common import Run
from psr.core_v4.interruption_probe import Learner as StopLearner


def test_core_math_references():
    result = checks.execute()
    assert result["mathematics"] == "PASS"
    assert result["R2"]["sequential_dr"] == pytest.approx(-1)
    assert result["R1_gaussian"][8]["variance"] == pytest.approx(53.59815, abs=0.00001)


def test_bundle_charges_full_probe_round_and_stops_with_unspent_budget():
    spec = Run("bundle_replay", "develop", "heterogeneous", "bundle", 35001, 1000)
    model = Learner(spec)
    initial = model.snapshot()
    cost = model.round_cost()
    assert model.update(cost - 1) == (0, {})
    used, breakdown = model.update(cost)
    assert used == cost and breakdown["probe_steps"] > 0
    assert used == sum(
        breakdown[k] for k in ("updates", "clone_updates", "probe_steps", "resets")
    )
    model.restore(initial)
    assert model.counts["updates"] == 0 and model.logs == []


def test_stop_snapshot_keeps_marginal_logs_and_restores_randomness():
    spec = Run(
        "interruption_probe", "develop", "contact8", "uniform_commit_dr", 35001, 192
    )
    model = StopLearner(spec, {"8": 0.000002})
    state = model.snapshot()
    model.update(192)
    goals = [r[2] for r in model.logs]
    model.restore(state)
    assert model.logs == []
    model.update(192)
    assert goals == [r[2] for r in model.logs]
    assert all(0 < r[8] < 1 for r in model.logs if 0 < r[4] < 8)


def test_frozen_best_fixed_label_dispatches_by_selected_length():
    spec = Run(
        "interruption_probe",
        "confirm",
        "unseen_contact16",
        "best_fixed",
        95001,
        192,
        fixed_k=1,
    )
    model = StopLearner(spec, {"16": 0.000002})
    model.update(192)
    assert np.count_nonzero(model.values) == 0
    assert len(model.logs) == 192
    assert all(row[9] == 0 and row[6] is None for row in model.logs)


def test_online_auc_discards_crossing_update(monkeypatch, tmp_path):
    clock = [0.0]

    class Toy:
        def __init__(self):
            self.initialization = {"test": True}
            self.state = 0

        def update(self, n):
            self.state += 1
            clock[0] += 2.0
            return min(8, n), {}

        def observe(self):
            return {"return": float(self.state)}

        def snapshot(self):
            return self.state

        def restore(self, x):
            self.state = x

    monkeypatch.setattr(runner, "OUT", tmp_path)
    monkeypatch.setattr(runner, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(runner, "learner", lambda spec, setup: Toy())
    spec = Run(
        "transport_ratio", "timed", "heldout_coupling", "identity", 95001, 64, 5.0
    )
    result = runner.run(spec, {}, monotonic() + 10)
    assert result["training_seconds"] == 4 and result["cutoff"]["overshoot"] == 1
    assert result["final_return"] == 2 and result["cutoff"]["discarded_cost"] == 8
    assert result["auc"] == pytest.approx(0.8)
    assert np.all([point["online_seconds"] <= 5 for point in result["curve"]])
