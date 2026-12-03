from types import SimpleNamespace

import numpy as np
import pytest

from psr.core_v5 import selection
from psr.core_v5.common import C


class OrderedTrials:
    uniform = np.full(3, 1 / 3)
    ledger = selection.Ledger(60.0)

    def __init__(self, success_for_alternative):
        self.success_for_alternative = success_for_alternative
        self.visits = []

    def branch(self, mixture):
        return mixture

    def episodes(self, state, ids):
        self.visits.append((tuple(state), tuple(ids)))
        alt = self.success_for_alternative and np.array_equal(
            state, C["alternatives"][0]
        )
        return [
            {"task": task, "reset_id": reset, "success": int(alt)}
            for task in ["a", "b", "c"]
            for reset in ids
        ]


@pytest.mark.parametrize(
    "all_success,chosen", [(True, "alternative_1"), (False, "uniform")]
)
def test_finite_selector_requires_paired_separation(monkeypatch, all_success, chosen):
    # Candidates are injected here so this test exercises the paired procedure,
    # including adaptive stopping, independently of training and simulators.
    monkeypatch.setattr(
        selection, "aioli_success", lambda trials, prior, ids: (trials.uniform, {})
    )
    monkeypatch.setattr(
        selection, "datamil_group_meta", lambda trials: (np.array([0.5, 0.5, 0.0]), {})
    )
    trials = OrderedTrials(all_success)
    _, detail, _ = selection.finite_selector(trials, trials.uniform, list(range(12)))
    assert detail["chosen"] == chosen
    assert len(detail["looks"]) <= len(C["selection_rollout_batches"])
    assert all(min(ids) >= C["calibration_per_task"] for _, ids in trials.visits)
    assert len(detail["mixtures"]) == 4  # calibration recommendation equals uniform
    assert set(detail["episodes"][chosen][i]["task"] for i in range(3)) <= {
        "a",
        "b",
        "c",
    }


def test_probe_rejects_terminal_pool():
    with pytest.raises(ValueError, match="probe-only"):
        selection.Trials(None, None, "cpu", SimpleNamespace(kind="eval"), None)


def test_paired_interval_discordance_and_no_difference():
    alpha = 0.01
    lo, hi = selection.bounded_interval(np.zeros(12), alpha)
    assert lo < 0 < hi
    lo, hi = selection.bounded_interval(np.ones(24), alpha)
    assert lo > 0.5 and hi == 1.0
    lo, hi = selection.bounded_interval(-np.ones(24), alpha)
    assert hi < -0.5 and lo == -1.0


def test_uniform_pays_for_main_training_without_probes(monkeypatch):
    from psr.core_v5.bc import Trainer, install_seed
    from psr.core_v5.pilot import main_trace

    class Fixture:
        tasks = ["a", "b", "c"]
        fingerprint = "fixture"
        dim = 3

        def windows(self, split, group):
            return 1

        def batch(self, split, group, indices):
            shape = (len(indices), C["sequence"])
            return np.zeros((*shape, self.dim), dtype=np.float32), np.zeros(
                (*shape, 7), dtype=np.float32
            )

    monkeypatch.setitem(C, "K", 2)
    monkeypatch.setitem(C, "batch", 6)
    monkeypatch.setitem(C, "hidden", 4)
    install_seed(2)
    data = Fixture()
    anchor = Trainer(data, 2, "cpu").snapshot()
    trace, record = main_trace(
        "uniform", data, anchor, "cpu", SimpleNamespace(kind="probe"), 0.3, []
    )
    assert record["completed_main_steps"] >= C["K"]
    assert "probe_episodes_completed" not in record["operations"]
    assert "clone_updates" not in record["operations"]
    assert "clone_restore" not in record["charged_seconds"]
    assert all(lo < hi and hi <= 0.3 for (lo, _), (hi, _) in zip(trace, trace[1:]))
