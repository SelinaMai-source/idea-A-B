import hashlib
import json
import tarfile

import numpy as np

from psr.core_v6.common import OUT, ROOT
from psr.core_v6.decision import TestTrials as ArtificialTrials, paired_decisions
from psr.core_v6.libero import DemoData
from psr.core_v6.oracle import metric_with_jacobian, systems, verify_metric
from psr.core_v6.sampling import exact_checks, importance, make_blocks


def test_exact_sampling_checks_and_nondivisible_inclusion():
    check = exact_checks()
    np.testing.assert_allclose(
        [r["metric_variance"] for r in check["single_draw"]],
        [54.5, 103.0, 42.25],
        atol=1e-12,
    )
    w = np.arange(1.0, 8.0) / 28
    gradients = np.arange(21.0).reshape(7, 3)
    blocks = make_blocks(gradients, w, 3, np.random.default_rng(3), np.eye(3))
    assert sorted(blocks.ravel()) == list(range(9))
    actual = np.vstack((9 * gradients * w[:, None], np.zeros((2, 3))))
    np.testing.assert_allclose(actual[blocks].mean(axis=1).mean(axis=0), w @ gradients)
    q = importance(gradients, w, np.zeros((3, 3)), 0.1)
    np.testing.assert_allclose(q, w)


def test_exact_oracle_closed_loop_gradient():
    for s in systems():
        m, _ = metric_with_jacobian(s, np.zeros((2, 2)))
        assert np.linalg.eigvalsh(m).min() >= -1e-12
        assert verify_metric(s) < 1e-5


def test_two_acceptable_challengers_do_not_make_fallback_mandatory():
    first, second = np.eye(3)[:2]
    trial = ArtificialTrials([first, second])
    out, record = paired_decisions(
        [("uniform", trial.uniform), ("first", first), ("second", second)],
        trial,
        [6, 9],
    )
    np.testing.assert_array_equal(out, first)
    assert record["chosen"] == "first"
    assert all(s["passes"] for s in record["looks"][0]["stats"])


def test_first_rolling_window_does_not_read_future_rows():
    x = np.repeat(np.arange(30, dtype=np.float32)[:, None], 29, axis=1)
    a = np.repeat(np.arange(30, dtype=np.float32)[:, None], 7, axis=1)
    d = DemoData([[(f"demo_{i}", x, a) for i in range(10)]] * 3, "rolling_privileged")
    features, act = d.batch("train", 0, np.array([0, 1, 30]))
    assert (features[0] == features[0, 0]).all()
    assert act[0, -1, 0] == 0 and act[1, -1, 0] == 1 and act[-1, -1, 0] == 0
    assert (features[1, :-1] == features[1, 0]).all()
    assert not (features[1, -1] == features[1, 0]).all()


def test_existing_execution_snapshots_preserve_original_bytes():
    for path in (OUT / "provenance").glob("*.json"):
        manifest = json.loads(path.read_text())
        snapshot = ROOT / manifest["snapshot"]
        assert (
            hashlib.sha256(snapshot.read_bytes()).hexdigest()
            == manifest["snapshot_sha256"]
        )
        with tarfile.open(snapshot, "r:gz") as archive:
            assert set(archive.getnames()) == set(manifest["source_sha256"])
            for name, digest in manifest["source_sha256"].items():
                assert (
                    hashlib.sha256(archive.extractfile(name).read()).hexdigest()
                    == digest
                )


def test_oracle_block_training_and_audit_handles_padding(monkeypatch):
    from dataclasses import replace
    from time import monotonic
    from psr.core_v6.common import C
    from psr.core_v6.oracle import run_one

    monkeypatch.setitem(C, "oracle_n", 11)
    monkeypatch.setitem(C, "oracle_equal_updates", 16)
    system = systems()[0]
    sample = replace(system, x=system.x[:11], u=system.u[:11])
    run, audit = run_one(sample, "metric_blocks_ema", 47, 0.1, True, monotonic() + 5)
    assert run["updates"] == 16
    assert run["examples_seen"] == 16 * 11
    assert audit[0]["mean_l2_error"] < 1e-12
    assert audit[0]["metric_variance"] == 0
