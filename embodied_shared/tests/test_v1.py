import statistics
from types import SimpleNamespace

import pytest

from embodied_shared.v1.long import aggregate, exclusion
from embodied_shared.v1.protocol import (
    SEEDS,
    BUDGETS,
    paired,
    freeze,
    reject_leakage,
    Checkpoint,
    execute,
)
from embodied_shared.v1.reports import load, EVIDENCE, audit, inventory, diagnose


def fixture():
    return [
        dict(
            method=m,
            seed=s,
            value=v,
            sample_hash=str(s),
            split="dev",
            budget={k: 5 for k in BUDGETS},
            spent={k: 4 for k in BUDGETS},
        )
        for m, vals in (
            ("ours", [3, 4, 5, 7, 9]),
            ("a", [1, 2, 1, 4, 5]),
            ("b", [2, 3, 4, 5, 6]),
        )
        for s, v in zip(SEEDS, vals)
    ]


def test_stats():
    from scipy.stats import ttest_rel

    scores = paired(fixture()[::-1], "ours", ["a", "b"])
    expected = [2, 2, 4, 3, 4]
    assert scores["a"]["paired"] == expected
    assert scores["a"]["delta_std"] == pytest.approx(statistics.stdev(expected))
    assert scores["a"]["p"] == pytest.approx(
        ttest_rel([3, 4, 5, 7, 9], [1, 2, 1, 4, 5]).pvalue
    )
    a, b = sorted((scores["a"], scores["b"]), key=lambda s: s["p"])
    assert a["holm"] == pytest.approx(2 * a["p"])
    assert b["holm"] == pytest.approx(max(2 * a["p"], b["p"]))
    assert a["ci95"][0] < a["delta"] < a["ci95"][1]


def test_degenerate_statistic():
    data = fixture()
    for r in data:
        r["value"] = 1
    result = paired(data, "ours", ["a", "b"])
    assert result["a"]["p"] is None and result["b"]["holm"] is None
    assert result["a"]["ci95"] == [0, 0]


def test_invalid_comparisons():
    for change in ("dup", "missing", "overspend", "different", "nan", "ids"):
        data = fixture()
        if change == "dup":
            data.append(data[0])
        if change == "missing":
            data.pop()
        if change == "overspend":
            data[0]["spent"]["context"] = 6
        if change == "different":
            data[0]["budget"]["probes"] = 10
        if change == "nan":
            data[0]["value"] = float("nan")
        if change == "ids":
            data[0]["sample_hash"] = "other"
        with pytest.raises(ValueError):
            paired(data, "ours", ["a", "b"])


def test_freeze(tmp_path):
    groups = {"train": [1, 2], "dev": [3], "test": [4]}
    with pytest.raises(ValueError):
        reject_leakage(dict(groups, test=[2]))
    path = tmp_path / "lock"
    data = fixture()
    data[2]["split"] = "test"
    with pytest.raises(ValueError):
        freeze(path, {}, groups, data, "ours", ["a", "b"], 1)
    assert freeze(path, {}, groups, fixture(), "ours", ["a", "b"], 1)["baseline"] == "b"
    with pytest.raises(FileExistsError):
        freeze(path, {}, groups, fixture(), "ours", ["a", "b"], 1)


@pytest.mark.parametrize("stage", ["train", "evaluate"])
def test_resume(tmp_path, stage):
    path = tmp_path / (stage + ".json")
    cp = Checkpoint(path, "run-a")
    cp.store(10, {"weights": "digest", "rng": 123})
    assert Checkpoint(path, "run-a").read()["cursor"] == 10
    with pytest.raises(ValueError):
        Checkpoint(path, "run-b").read()
    with pytest.raises(ValueError):
        cp.store(8, {})
    cp.store(11, {}, finished=True)
    with pytest.raises(ValueError):
        cp.store(12, {})
    path.write_text(path.read_text().replace('"cursor": 11', '"cursor": 12'))
    with pytest.raises(ValueError):
        cp.read()


def test_denominators():
    data = load(EVIDENCE / "long_bm25.json")
    assert [r[1] for r in diagnose(data)] == [419, 470, 500]
    assert round(diagnose(data)[0][2], 3) == 0.568
    assert round(diagnose(data)[2][2], 3) == 0.634
    assert next(r for r in inventory() if r["key"] == "bm25")["status"] == "MISMATCH"
    with pytest.raises(ValueError):
        aggregate(data["rows"][:-1])
    assert exclusion({"question_id": "a_abs"}) == "abstention"
    assert (
        exclusion(
            {
                "question_id": "a",
                "haystack_sessions": [[{"role": "assistant", "has_answer": True}]],
            }
        )
        == "no_user_target"
    )


def test_no_v0_fallback():
    with pytest.raises(ValueError, match="method absent"):
        execute(SimpleNamespace(direction="06", seed=42, method="whi", stage="train"))


def test_reports():
    assert len({d for r in inventory() for d in r["directions"]}) == 10
    audit()


def test_video_range_and_cleanup(monkeypatch, tmp_path):
    import io
    import zipfile
    from embodied_shared.v1 import video

    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", allowZip64=True) as out:
        for episode in (1, 2):
            out.writestr(f"benchmark/task_{episode}/frame_intervals.pik", b"index")
            out.writestr(
                f"benchmark/task_{episode}/script/0/Action_0001_0_normal.png",
                bytes(range(170)),
            )
    blob = b.getvalue()
    tag = ["original"]

    class Reply:
        def __init__(self, lo, hi):
            self.status_code = 206
            self.raw = io.BytesIO(blob[lo : hi + 1])
            self.headers = {
                "ETag": tag[0],
                "Content-Range": f"bytes {lo}-{hi}/{len(blob)}",
            }

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.raw.close()

    def reply(self, url, headers, **kw):
        return Reply(*map(int, headers["Range"].split("=")[1].split("-")))

    monkeypatch.setattr(video.requests.Session, "get", reply)
    got = []

    def check(n, folder):
        assert len(list(tmp_path.iterdir())) == 1
        assert (folder / "script/0/Action_0001_0_normal.png").read_bytes() == bytes(
            range(170)
        )
        got.append(n)

    with (
        video.RangeArchive(block_size=43) as stream,
        zipfile.ZipFile(stream) as archive,
    ):
        video.episodes(archive, {1, 2}, tmp_path, check, completed=[1])
        assert got == [2] and not list(tmp_path.iterdir())
        with pytest.raises(ValueError, match="Missing benchmark"):
            video.episodes(archive, {3}, tmp_path, check)
        tag[0] = "different"
        stream.block.cache_clear()
        stream.seek(0)
        with pytest.raises(IOError, match="changed"):
            stream.read(100)


def test_video_invalid_name_or_no_range(tmp_path, monkeypatch):
    import io
    import zipfile
    from embodied_shared.v1 import video

    with zipfile.ZipFile(io.BytesIO(), "w") as archive:
        archive.writestr("task_1/../../outside", "bad")
        with pytest.raises(ValueError, match="Invalid archive path"):
            video.episodes(archive, {1}, tmp_path, None)
    for code in (403, 200):
        monkeypatch.setattr(
            video.requests.Session,
            "get",
            lambda *a, **kw: SimpleNamespace(status_code=code, close=lambda: None),
        )
        with pytest.raises(IOError, match=str(code)):
            video.RangeArchive()


def test_release_mask():
    x = next(r for r in inventory() if r["key"] == "contriever")
    assert x["status"] == "MISMATCH"
    assert x["release"]["n"] == 470
    assert round(x["release"]["value"], 3) == x["target"]
    assert x["release"]["within_precision"]


def test_vision_order_seeds_and_aggregate():
    from embodied_shared.v1 import cifar

    text = "\n".join(f"error % [{k}5]: {i}.00%" for i, k in enumerate(cifar.ORDER))
    runs = [dict(**cifar.parse("cotta", text), seed=s, seconds=0.5) for s in SEEDS]
    result = cifar.combine("cotta", runs)
    assert result == dict(n=750000, mean=7.0, sample_std=0, seconds=2.5)
    with pytest.raises(ValueError, match="Incomplete"):
        cifar.parse("cotta", text + "\n" + text)
    with pytest.raises(ValueError, match="Incomplete"):
        cifar.parse("tent_wrn", text)
    with pytest.raises(ValueError, match="seeds"):
        cifar.combine("cotta", runs[:-1])
    runs[1]["mean"] = 20
    with pytest.raises(ValueError, match="score"):
        cifar.combine("cotta", runs)


def test_stage_contracts():
    from embodied_shared.v1.reports import hypotheses
    from embodied_shared.v1.long import ROOT

    for k, (_, direction, *_) in hypotheses().items():
        folder = ROOT / "historical_v1" / direction
        cfg = load(folder / "config_v1.json")
        assert cfg["seeds"] == list(SEEDS)
        assert cfg["direction"] == k
        values = load(folder / "results/metrics_v1.json")
        assert cfg["required_baselines"] == list(values["baselines"])
        for kind, field in [("ablations", "ablations"), ("stress_test", "axes")]:
            spec = load(folder / f"results/{kind}_v1.json")
            assert spec["planned"] == cfg[field]
            if values["status"] == "BLOCKED":
                assert spec["observations"] is None and spec["statistics"] is None
                assert values["dev"] is None and values["test"] is None
                assert len(spec["blocking_baselines"]) > 0
        for row in values["original_task"].values():
            if row["value"] is not None:
                assert row["difference"] == pytest.approx(row["value"] - row["target"])


def test_resume_queue_completes_only_missing(monkeypatch, tmp_path):
    from embodied_shared.v1 import __main__ as cli, reports, plots

    evidence = tmp_path / "reproduction"
    evidence.mkdir()
    for key in (
        "gpu_stella",
        "long_stella",
        "gpu_tent_wrn",
        "cifar_tent_wrn",
        "cifar_source",
    ):
        (evidence / f"{key}.json").write_text("{}")
    events = []
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "worker", lambda cmd, deps, name: events.append(name))
    monkeypatch.setattr(
        cli.subprocess, "run", lambda *a, **kw: events.append("version")
    )
    monkeypatch.setattr(
        reports,
        "audit",
        lambda write=False: events.append("render" if write else "audit"),
    )
    monkeypatch.setattr(plots, "plot", lambda: events.append("plot"))
    cli.resume()
    assert events == [
        "version",
        "source",
        "norm",
        "tent_continual",
        "cotta",
        "render",
        "plot",
        "audit",
    ]
