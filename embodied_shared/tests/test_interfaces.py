"""Interface tests use analytic fixtures and never write research observations."""

import importlib
from pathlib import Path
import numpy as np
import pytest
import yaml
from run_pipeline import ORDER
from embodied_shared.core import seed_all


def fixture(kind, split):
    n = 320 if split == "train" else 64
    t = np.arange(n)
    x = np.cos(t[:, None] + np.arange(128)[None])
    p = np.ones((n, 7 if kind.startswith("meld") else 8))
    p[t, t % 7] = 4 + t % 5
    return x, p / p.sum(1, keepdims=True), t % 7, t // 8


@pytest.mark.parametrize("name", ORDER)
def test_finite_metrics(name, monkeypatch, tmp_path):
    seed_all(42)
    env, baseline, method = [
        importlib.import_module(name + "." + key)
        for key in ("env_data", "baseline", "method")
    ]
    cfg = yaml.safe_load((Path(name) / "config.yaml").read_text())
    monkeypatch.setattr("embodied_shared.core.features", fixture)
    if hasattr(env, "features"):
        monkeypatch.setattr(env, "features", fixture)
    if hasattr(env, "source"):
        env.source.cache_clear()
    if name == "08_DR_CR":
        f = tmp_path / "reflection.npz"
        np.savez(f, p=np.full((4, 2), 0.5), reasons=["A", "B", "A", "B"])
        monkeypatch.setattr(env, "cache_path", lambda *args: f)
    c = {k: v[0] if isinstance(v, list) else v for k, v in cfg["params"].items()}
    for k in ("steps", "epochs"):
        if k in c:
            c[k] = 4
    d = env.build(42, "dev", True, c)
    result = [baseline.run(b, d, c) for b in cfg["baselines"]]
    result.extend(
        method.run(d, c, corrected, ablated)
        for corrected, ablated in [(True, False), (False, False), (False, True)]
    )
    assert all(
        cfg["primary"] in row and all(np.isfinite(float(x)) for x in row.values())
        for row in result
    )
    if hasattr(env, "source"):
        env.source.cache_clear()
