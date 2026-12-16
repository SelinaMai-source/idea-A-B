from embodied_shared.core import paired, seed_all, atomic
from embodied_shared.data import records
import numpy as np
import json, torch


def test_stats():
    assert paired([0] * 3, [1] * 3, -1)["wins"]
    assert not paired([1, 2, 20], [0] * 3, 1)["wins"]
    assert not paired([1, 0, 1], [0] * 3, 1)["wins"]


def test_seeds():
    def draw():
        seed_all(42)
        return [np.random.random(), torch.rand(1).item()]

    assert draw() == draw()


def test_atomic(tmp_path):
    p = tmp_path / "x.json"
    atomic(p, {"stage": "done"})
    assert json.loads(p.read_text())["stage"] == "done"


def test_disjoint():
    for source in ["meld", "alfred"]:
        rows = records(source)
        groups = [{r[0] for r in v} for v in rows.values()]
        assert len(set.union(*groups)) == sum(map(len, groups))
        if source == "alfred":
            labels = [
                {" ".join(r[1].lower().split()) for r in v} for v in rows.values()
            ]
            assert len(set.union(*labels)) == sum(map(len, labels))


def test_dialogue_content_separation():
    import itertools
    from collections import defaultdict

    collections = []
    for rows in records("meld").values():
        grouped = defaultdict(list)
        for ident, text, _, speaker in rows:
            grouped[ident].append((text, speaker))
        collections.append({tuple(turns) for turns in grouped.values()})
    assert all(not a.intersection(b) for a, b in itertools.combinations(collections, 2))


def test_evaluation_is_reproducible():
    import importlib
    import yaml
    from pathlib import Path
    from embodied_shared.data import cache_path
    import pytest

    if not cache_path("meld_mask", "dev").exists():
        pytest.skip("requires the local frozen feature cache")
    env = importlib.import_module("09_DE_TTA.env_data")
    baseline = importlib.import_module("09_DE_TTA.baseline")
    config = yaml.safe_load(Path("09_DE_TTA/config.yaml").read_text())
    params = {
        k: v[0] if isinstance(v, list) else v for k, v in config["params"].items()
    }

    def repeat():
        env.source.cache_clear()
        seed_all(42)
        d = env.build(42, "dev", True, params)
        seed_all(42)
        return baseline.run("TENT", d, params)

    assert repeat() == repeat()
