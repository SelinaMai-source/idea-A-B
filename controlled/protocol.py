"""Deterministic per-seed records, immutable pre-test decisions and paired summaries."""

from importlib import import_module
from datetime import datetime, timezone
from scipy.stats import t
from .base import *
from embodied_shared.data import REV


def module(k):
    return import_module("controlled.d" + k)


def files(k):
    return {
        "01": [
            "controlled/alfred.json",
            *[
                f"../cache/embodied/{kind}-{s}.npz"
                for s in ["train", "dev", "test"]
                for kind in ["full", "short", "refuse"]
            ],
        ],
        "02": ["repos/MMToM-QA/files/multimodal_representations.json"],
        "03": ["../cache/embodied/reflection-train.npz"],
        "04": ["repos/overcooked_ai/src/overcooked_ai_py/mdp/overcooked_mdp.py"],
        "05": ["repos/overcooked_ai/src/overcooked_ai_py/mdp/overcooked_mdp.py"],
        "06": [
            "controlled/session_order.json",
            *[
                f"../workdir/reproduction/long_{m}.json"
                for m in ["bm25", "contriever", "stella"]
            ],
        ],
        "07": ["repos/DialFRED-code/data/dialfred_human_qa.csv"],
        "08": ["controlled/alfred.json", "controlled/alfred_traces.json"],
        "09": [
            "repos/emotionx/2019_Train_Friends.zip",
            *[f"../datasets/meld/{s}.csv" for s in ["train", "dev", "test"]],
            *[f"controlled/votes-{s}.npz" for s in ["train", "dev", "test"]],
        ],
        "10": ["repos/prism-alignment-code/data/utterances.jsonl"],
    }[k]


def design(k, m):
    from embodied_shared import data

    parent = Path(__file__).parent
    code = {
        name: sha(parent / name)
        for name in [
            "base.py",
            "language.py",
            "state.py",
            "protocol.py",
            "grids.py",
            "prepare.py",
            "alfred.py",
            "d" + k + ".py",
        ]
    }
    code["encoder"] = sha(Path(data.__file__))
    hashes = {s: sha(V / s) for s in files(k)}
    if k == "06":
        for p in m.ranked_paths():
            hashes["long/" + p.name] = digest(
                [sha(p / f"{i:03d}.json") for i in range(500)]
            )
    return dict(
        protocol="controlled-v1",
        direction=k,
        folder=FOLDERS[k],
        seeds=list(SEEDS),
        metric=m.METRIC,
        sign=m.SIGN,
        method=m.NAME,
        baselines=m.BASELINES,
        fair=getattr(m, "FAIR", m.BASELINES),
        ablations=m.ABLATIONS,
        budget=m.BUDGET,
        algorithm_code=code,
        inputs=hashes,
        qwen_revision=None if k in ["06", "10"] else REV,
    )


def verify_seed(k, m, r):
    required = {*m.BASELINES, m.NAME, *m.ABLATIONS}
    check(required <= set(r["main"]) and r["n"] > 1, "missing methods or samples")
    check(
        r["main"] == summary(r["conditions"], r["primary_conditions"]),
        "primary aggregation",
    )
    for c, row in r["conditions"].items():
        check(row.keys() == r["main"].keys(), "unpaired comparison")
        fields = row[m.NAME].keys()
        check(m.METRIC in fields, "metric missing")
        for method, obs in row.items():
            check(
                obs.keys() == fields and all(math.isfinite(v) for v in obs.values()),
                "invalid metrics",
            )
            if k == "06":
                p, b = c.split("/")
                check(
                    obs["probes"] == 50 * float(p[2:]) and obs["context"] == int(b[2:]),
                    "memory budget mismatch",
                )
            if k == "07":
                check(
                    0 <= obs["questions"] <= 2 and 0 <= obs["friction"] <= 0.360001,
                    "query cap",
                )
            if k == "05":
                check(
                    obs["interactions"] <= 12 and 0.60 < obs["bayes"] < 0.71,
                    "horizon or leakage",
                )
            if k == "10" and method != "No-Projection":
                check(obs["violation"] < 1e-7, "unsafe projection")
            if k == "03":
                check(obs["tail_utility"] <= obs["utility"] + 1e-7, "wrong tail")
            if k == "01":
                check(
                    0 <= obs["size"] <= 8
                    and obs["worst_coverage"] <= obs["coverage"] + 1e-7,
                    "coverage bounds",
                )
            if k not in ("05", "07"):
                check(
                    obs["interactions"] == row[m.NAME]["interactions"],
                    "unequal exposure",
                )
    digest(r)


def sanity(k, m):
    model = fit_binary([[-2], [-1], [1], [2]], [0, 0, 1, 1])
    check(model([[1]])[0] > 0.5 > model([[-1]])[0], "cross entropy update")
    if k == "02":
        check(
            m.rejection(np.array([0]), 1.0, 1) > m.rejection(np.array([0]), 1.0, 0),
            "wrong cost direction",
        )
        check(
            set(m.REGIMES) == {"aligned", "persuasion", "cheap_talk", "noisy_vision"},
            "conflict cases",
        )
    if k == "04":
        p = m.ppo(np.array([0.5, 0.5]), np.array([1.0, -1.0]))
        check(p[0] > 0.5 > p[1], "PPO sign")
    if k == "06":
        check(m.table().shape == (12, 41) and np.ptp(m.table()) > 0, "index range")
    if k == "07":
        check(
            m.plan(np.array([0.1, 0.2]), np.array([0.2, 0.01]), 2) == 1
            and m.plan(np.array([0.1]), np.array([0.2]), 2) is None,
            "stopping",
        )
    if k == "10":
        row = np.array([[0.1, 0.9]])
        check(
            (m.project(row, np.array([[0.0, 1.0]]))[0, 1] <= 0.300001),
            "risk projection",
        )
    if k == "05":
        check(
            list(m.optimal(np.stack([np.zeros(12), np.ones(12)]), 0.385, 0.05))
            == [12, 0],
            "stopping direction",
        )
    if k == "08":
        z = np.tile([0, 1, 1, 0], (2, 60))
        a = np.tile([0, 0, 1, 1], (2, 60))
        check((m.aipw(z, a, a)[0] > 0.9).all(), "AIPW direction")
    if k == "03":
        check(np.isclose(m.cvar([0, 1, 4], [1, 2, 7], 0.2), 0.5), "partial mass")
    if k == "09":
        u = np.eye(7)[:2]
        x = m.filtered(u, [0, 1], [0.1, 0.1], m.NAME)
        check(
            np.allclose(x[1], m.filtered(u[1:], [1], [0.1], m.NAME)[0]), "speaker reset"
        )
    if k == "01":
        check(
            m.quantile([0.1, 0.3, 0.2], 0.5) == 0.2
            and np.isinf(m.quantile([0.1], 0.05)),
            "conformal quantile",
        )


def estimate(v):
    return dict(mean=rate(v), std=float(np.std(v, ddof=1)))


def aggregate(records):
    check(list(records) == list(map(str, SEEDS)), "seed order")
    first = next(iter(records.values()))
    return {
        m: {k: estimate([r[m][k] for r in records.values()]) for k in fields}
        for m, fields in first.items()
    }


def paired(records, m):
    out = {}
    for name in m.BASELINES + m.ABLATIONS:
        diff = [r[m.NAME][m.METRIC] - r[name][m.METRIC] for r in records.values()]
        est = estimate(diff)
        a = est["mean"]
        se = est["std"] / np.sqrt(len(diff))
        half = float(t.ppf(0.975, len(diff) - 1) * se)
        p = None if se < 1e-14 else float(2 * t.sf(abs(a) / se, len(diff) - 1))
        out[name] = dict(
            paired=diff,
            delta=a,
            std=est["std"],
            ci95=[a - half, a + half],
            p=p,
            holm=None,
        )
    last = 0.0
    for i, row in enumerate(
        sorted(out.values(), key=lambda r: 1.0 if r["p"] is None else r["p"])
    ):
        if row["p"] is not None:
            last = max(last, min(1.0, (len(out) - i) * row["p"]))
            row["holm"] = last
    return out


def collect(runs, m):
    main = {s: r["main"] for s, r in runs.items()}
    return dict(
        raw=main,
        statistics=aggregate(main),
        paired=paired(main, m),
        samples={
            s: {k: v for k, v in r.items() if k not in ["conditions", "main"]}
            for s, r in runs.items()
        },
    )


def selection(cfg, dev):
    stats = dev["statistics"]
    fair = cfg["fair"]
    return max(
        fair,
        key=lambda method: (
            cfg["sign"] * stats[method][cfg["metric"]]["mean"],
            -stats[method].get("size", {}).get("mean", 0),
        ),
    )


def freeze(path, cfg, dev):
    candidates = [x[cfg["metric"]]["mean"] for x in dev["statistics"].values()]
    check(
        np.ptp(candidates) > 1e-10
        or any(v[cfg["metric"]]["std"] > 1e-10 for v in dev["statistics"].values()),
        "degenerate dev outcome",
    )
    core = dict(design=cfg, dev_digest=digest(dev), selected=selection(cfg, dev))
    if path.exists():
        lock = load(path)
        check(
            all(lock[k] == v for k, v in core.items()),
            "locked dev or configuration changed",
        )
    else:
        lock = dict(**core, locked_at=datetime.now(timezone.utc).isoformat())
        save(path, lock)
    return lock


def run_seed(k, m, work, identity, split, seed, lock):
    check(
        split == "dev"
        or (split == "test" and lock and load(work / "test.lock") == lock),
        "test before lock",
    )
    path = work / identity / split / f"{seed}.json"
    ticket = digest([identity, split, seed, lock])
    if not path.exists():
        print(k, split, seed, "start", flush=True)
        row = m.evaluate(split, seed)
        verify_seed(k, m, row)
        save(path, dict(id=ticket, row=row, hash=digest(row)))
    obj = load(path)
    r = obj["row"]
    check(obj["id"] == ticket and digest(r) == obj["hash"], "resume signature mismatch")
    verify_seed(k, m, r)
    print(k, split, seed, "verified", r["n"], flush=True)
    return r


def run(k, stage="evaluate", seed=None, method=None):
    m = module(k)
    check(
        method is None or method in [m.NAME, *m.BASELINES, *m.ABLATIONS],
        "method absent from controlled family",
    )
    check(seed is None or seed in SEEDS, "unexpected seed")
    sanity(k, m)
    cfg = design(k, m)
    identity = digest(cfg)
    work = CACHE / "runs" / FOLDERS[k]
    path = work / "test.lock"
    if path.exists():
        check(load(path)["design"] == cfg, "changed inputs after lock")
    os.environ["CONTROLLED_CHECKPOINT"] = str(work / identity / "optim")
    seeds = SEEDS if seed is None or stage == "evaluate" else (seed,)
    dev = {str(s): run_seed(k, m, work, identity, "dev", s, None) for s in seeds}
    if stage == "train" and seed is not None:
        return
    lock = freeze(path, cfg, collect(dev, m))
    print(k, "locked", digest(lock), lock["selected"], flush=True)
    if stage == "train":
        return
    test = {
        str(s): run_seed(k, m, work, identity, "test", s, lock)
        for s in (SEEDS if seed is None else (seed,))
    }
    if seed is not None:
        return
    from .report import publish

    publish(k, m, lock, dev, test)


def execute(args):
    from .language import release

    check(args.direction in ORDER, "unknown direction")
    check(
        getattr(args, "step", None) is None and getattr(args, "batch", None) is None,
        "resume reads the committed cursor automatically",
    )
    try:
        run(args.direction, args.stage, args.seed, args.method)
    finally:
        release()
