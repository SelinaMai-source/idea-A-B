import json
import numpy as np
import torch
import pytest
from controlled import protocol as p
from controlled.state import rounds


@pytest.mark.parametrize("k", p.ORDER)
def test_updates(k):
    m = p.module(k)
    assert m.NAME not in m.BASELINES + m.ABLATIONS
    assert not set(m.BASELINES) & set(m.ABLATIONS)
    p.sanity(k, m)


def test_holm():
    m = p.module("03")
    values = {
        str(s): {
            x: {m.METRIC: (j + 1) * i / 10}
            for i, x in enumerate([m.NAME, *m.BASELINES, *m.ABLATIONS])
        }
        for j, s in enumerate(p.SEEDS)
    }
    out = p.paired(values, m)
    assert out["Reflexion"]["delta"] == pytest.approx(-0.3)
    assert all(v["holm"] >= v["p"] for v in out.values())
    with pytest.raises(ValueError):
        p.aggregate(dict(list(values.items())[:-1]))


def test_lock(tmp_path):
    cfg = dict(metric="x", fair=["a", "b"], sign=1)
    dev = dict(statistics={"a": {"x": dict(mean=2)}, "b": {"x": dict(mean=1)}})
    path = tmp_path / "test.lock"
    assert p.freeze(path, cfg, dev)["selected"] == "a"
    assert p.freeze(path, cfg, dev) == p.load(path)
    dev["statistics"]["b"]["x"]["mean"] = 3
    with pytest.raises(ValueError):
        p.freeze(path, cfg, dev)
    with pytest.raises(ValueError):
        p.run_seed("03", p.module("03"), tmp_path, "test", "test", 42, None)


def test_resume_rounds(tmp_path, monkeypatch):
    def simulate(cut):
        net = torch.nn.Linear(1, 1)
        opt = torch.optim.Adam(net.parameters(), lr=0.1)
        gen = np.random.default_rng(52)
        for t in rounds("unit", 6, [net], opt, gen):
            if t == cut:
                break
            loss = (net(torch.randn(5, 1)) - float(gen.normal())).square().sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return torch.cat([x.flatten() for x in net.parameters()])

    torch.manual_seed(33)
    monkeypatch.delenv("CONTROLLED_CHECKPOINT", raising=False)
    wanted = simulate(-1)
    monkeypatch.setenv("CONTROLLED_CHECKPOINT", str(tmp_path))
    torch.manual_seed(33)
    simulate(2)
    assert torch.equal(wanted, simulate(-1))


def test_batch_resume(tmp_path, monkeypatch):
    from controlled import language as l

    monkeypatch.setattr(l, "CACHE", tmp_path)
    calls = []

    def fn(v):
        calls.append(v)
        return np.array(v)

    for _ in range(2):
        assert l.batches("resume", [1, 2, 1, 3], fn, 2).tolist() == [1, 2, 1, 3]
    assert calls == [[1, 2], [3]]


def test_aligned_groups():
    if not (p.CACHE / "alfred.json").exists():
        pytest.skip("optional raw data")
    raw = p.load(p.CACHE / "alfred.json")
    ids = [set(x[0] for x in raw[k]) for k in ["train", "dev", "test"]]
    assert sum(map(len, ids)) == len(set.union(*ids))


def test_corruption():
    m = p.module("06")
    row = {
        x: dict(interactions=50.0, recall=0.2, context=5.0, probes=10.0)
        for x in [*m.BASELINES, m.NAME, *m.ABLATIONS]
    }
    obj = p.result({"P=0.2/B=5": row}, ["P=0.2/B=5"], 3, [1, 2, 3])
    p.verify_seed("06", m, obj)
    row[m.NAME]["probes"] = 11
    obj["main"][m.NAME]["probes"] = 11
    with pytest.raises(ValueError):
        p.verify_seed("06", m, obj)
