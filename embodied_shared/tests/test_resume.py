"""Crash after a completed seed and before the test gate. No research data used."""

from pathlib import Path
import shutil, json
from types import SimpleNamespace
import pytest
from embodied_shared import experiment as runner


def test_restart_and_test_gate(tmp_path, monkeypatch):
    (tmp_path / "embodied_shared").mkdir()
    for module in ("data", "core", "experiment"):
        src = Path("embodied_shared") / (module + ".py")
        shutil.copy(src, tmp_path / src)
    name = "01_RA_ACP"
    target = tmp_path / name
    (target / "results").mkdir(parents=True)
    for path in ("config.yaml", "baseline.py", "method.py", "env_data.py"):
        shutil.copy(Path(name) / path, target / path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "cache_path", lambda *_: target / "config.yaml")
    monkeypatch.setattr(runner, "features", lambda *_: ([], [], [0]))
    count = []

    def baseline(method, d, c):
        count.append((method, d))
        if len(count) == 4:
            raise InterruptedError()
        return dict(window_deviation=float(d[2]))

    def build(seed, split, hard, params):
        if split == "test":
            assert (target / "results/lock.json").exists()
        return seed, split, hard

    stubs = {
        "baseline": SimpleNamespace(run=baseline),
        "env_data": SimpleNamespace(build=build),
        "method": SimpleNamespace(run=lambda *_: dict(window_deviation=0.5)),
    }
    original = runner.importlib.import_module

    def module(key, *args):
        if key.startswith(name + "."):
            return stubs[key.split(".")[-1]]
        return original(key, *args)

    monkeypatch.setattr(runner.importlib, "import_module", module)
    with pytest.raises(InterruptedError):
        runner.experiment(name)
    assert len(json.loads((target / "results/seeds.json").read_text())["runs"]) == 3
    runner.experiment(name)
    assert count.count(count[0]) == 1
    assert any(d[1] == "test" for _, d in count)
    before = len(count)
    runner.experiment(name)
    assert len(count) == before
    with (target / "config.yaml").open("a") as out:
        out.write("\n")
    with pytest.raises(RuntimeError, match="mismatch"):
        runner.experiment(name)
