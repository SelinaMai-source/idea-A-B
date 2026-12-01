"""Validate the actual run schedule, held-out pairs, and paid diagnostic traces."""

from collections import Counter, defaultdict
import csv
import gzip
import itertools
import json
import math
from statistics import mean, stdev

from scipy.stats import t

from psr.core_v4.common import C, OUT, ROOT, load, write


def audit_pairs(rows, pairs):
    sample = defaultdict(list)
    for p in pairs:
        ids = p["route"], p["scene"], p["phase"]
        diffs = [
            rows[(*ids, p["candidate"], seed)][p["endpoint"]]
            - rows[(*ids, p["control"], seed)][p["endpoint"]]
            for seed in C["confirmation_seeds"]
        ]
        assert diffs == [value["difference"] for value in p["per_seed"]]
        assert sum(d > 0 for d in diffs) == p["wins"]
        estimate = mean(diffs)
        n = len(diffs)
        sd = stdev(diffs) / n**0.5
        radius = float(t.ppf(0.975, n - 1)) * sd
        assert math.isclose(estimate, p["mean"], abs_tol=1e-12)
        assert all(
            math.isclose(x, y, abs_tol=1e-12)
            for x, y in zip(p["ci95"], (estimate - radius, estimate + radius))
        )
        ordinary = (
            float(2 * t.sf(abs(estimate / sd), n - 1)) if sd else float(estimate == 0)
        )
        assert math.isclose(p["p"], ordinary, abs_tol=1e-13)
        sample[p["route"], p["phase"]].append(p)
    for family in sample.values():
        bound = 0.0
        for i, p in enumerate(sorted(family, key=lambda p: p["p"])):
            bound = max(bound, min(1.0, (len(family) - i) * p["p"]))
            assert math.isclose(bound, p["p_holm"], abs_tol=1e-13)


def trace_checks(raw):
    count = Counter()
    max_propensity_error = 0.0
    index_file = OUT / "trace_storage.json"
    storage = load(index_file) if index_file.exists() else {}
    archived = {r["name"]: r for r in storage.get("timed_R2", []) if not r["published"]}
    for case in raw:
        cfg = case["config"]
        if cfg["phase"] not in ("confirm", "timed") or not case.get("trace"):
            continue
        path = OUT / "runs" / case["trace"]["file"]
        if path.name in archived:
            path = ROOT / storage["archive_relative_to_project"] / path.name
            if not path.exists():
                count["archived_local_traces_unavailable"] += 1
                continue
        data = json.loads(gzip.decompress(path.read_bytes()))
        if cfg["route"] == "interruption_probe":
            H = case["metadata"]["initialization"]["H"]
            history = []
            assert len(data["rows"]) == case["cost"]
            for selection in data["probe_selection"]:
                q = selection["q"]
                assert math.isclose(sum(q), 1.0)
                assert min(q[0], q[-1]) >= C["R2"]["q_floor"]
                assert (
                    sum(x * y for x, y in zip(q, (1, 2, 4, H)))
                    <= selection["budget"] + 1e-12
                )
                count["probe_distribution_checks"] += 1
            events = data["rows"]
            if cfg["phase"] == "timed":
                horizon = C["R2"]["episode_steps"]
                total = len(events) // horizon
                # Thin whole episodes to bound audit cost while retaining every run.
                selected = sorted({i * (total - 1) // 15 for i in range(16)})
                events = [
                    r for i in selected for r in events[i * horizon : (i + 1) * horizon]
                ]
            for row in events:
                (
                    ep,
                    timestep,
                    _,
                    _,
                    age,
                    m,
                    q,
                    e,
                    recorded,
                    action,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    target,
                ) = row
                if timestep == 0:
                    history = []
                if not q:
                    continue
                if age in (0, H):
                    expected = 0.0
                    assert target == 0 and action == 0
                else:
                    assert len(history) == age - 1
                    lengths = (1, 2, 4, H)
                    p0 = sum(
                        w * math.prod(history[k - 1 :]) for w, k in zip(q, lengths)
                    )
                    p1 = sum(
                        w * math.prod([*history, e][k - 1 :])
                        for w, k in zip(q, lengths)
                    )
                    expected = p1 / p0
                    assert 0 < expected < 1
                    if m > age:
                        assert action == 1
                max_propensity_error = max(
                    max_propensity_error, abs(expected - recorded)
                )
                history = [*history, e] if action else []
                count["reactive_steps"] += 1
            count["reactive_run_traces"] += 1
        else:
            totals = data["counters"]
            assert (
                sum(
                    totals[k]
                    for k in ("updates", "clone_updates", "probe_steps", "resets")
                )
                == case["cost"]
            )
            for line in data["bundle_allocation"]:
                curves = [line["curves"][i] for i in line["selected"]]
                oracle = 0.0
                for keys in itertools.product(*curves):
                    if sum(map(int, keys)) <= C["R3"]["round_updates"]:
                        oracle = max(
                            oracle,
                            math.prod(curve[k] for curve, k in zip(curves, keys)),
                        )
                assert math.isclose(
                    math.exp(line["predicted_log_product"]), oracle, abs_tol=1e-13
                )
                count["replay_allocations"] += 1
            count["replay_run_traces"] += 1
    assert max_propensity_error < 1e-12
    return dict(count), max_propensity_error


def independent_transport_diagnostics():
    import torch

    from psr.cpu_gate_v3.objectives import ppo_gate
    from psr.core_v4.checks import Nonlinear
    from psr.core_v4.transport_ratio import old_means, transport
    from psr.samplers.strict import Chain

    torch.set_num_threads(1)
    n = C["R1"]["independent_clipping_diagnostic_pairs"]
    generator = torch.Generator().manual_seed(11145677)
    x = torch.randn(n, 1, dtype=torch.float64, generator=generator)
    old, new = Nonlinear(0.0), Nonlinear(0.28)
    chain = Chain(L=2, K=1, sigma=0.55)
    trace, _ = chain.sample(old, x, generator)
    frozen = old_means(chain, old, x, trace)
    advantage = trace[:, -1, 0, 0] - 0.3 * x[:, 0]
    stats = []
    reference_gate = None
    for strength in (0, 0.5, 1):

        def ratio(parameter):
            def current(z, t, o):
                return torch.func.functional_call(new, {"param": parameter}, (z, t, o))

            return transport(chain, current, x, trace, frozen, strength)[1].exp()

        value, grad = torch.func.jvp(
            ratio, (new.param.detach(),), (torch.ones_like(new.param),)
        )
        gate = ppo_gate(value, advantage)
        if reference_gate is None:
            reference_gate = gate
        clipped_gradient = grad * advantage * gate
        stats.append(
            dict(
                alpha=strength,
                n=n,
                ratio_mean=float(value.mean()),
                ratio_mean_se=float(value.std() / n**0.5),
                ratio_variance=float(value.var()),
                gradient_variance=float(clipped_gradient.var()),
                clipping_fraction=float((~gate).double().mean()),
                gate_disagreement_vs_identity=float(
                    (gate != reference_gate).double().mean()
                ),
            )
        )
    write(OUT / "independent_transport_mc.json", stats)
    return len(stats)


def main():
    raw = [load(x) for x in sorted((OUT / "runs").glob("*.json"))]
    lookup = {
        (s["route"], s["scene"], s["phase"], s["method"], s["seed"]): r
        for r in raw
        if (s := r["config"]) and r["status"] == "COMPLETE"
    }
    inventory = load(OUT / "inventory.json")
    assert all(
        r["expected"] == r["complete"] and not r["absent"] for r in inventory.values()
    )
    stats = load(OUT / "paired_comparisons.json")
    audit_pairs(lookup, stats)
    groups = defaultdict(list)
    for (route, scene, phase, _, seed), value in lookup.items():
        groups[route, scene, phase, seed].append(value["metadata"])
    for (route, scene, phase, seed), group in groups.items():
        assert len({g["evaluation_seed"] for g in group}) == 1
        assert len({g["training_seed"] for g in group}) == 1
        init = (
            "actor"
            if route == "transport_ratio"
            else "pool_fingerprint"
            if route == "bundle_replay"
            else "generator"
        )
        assert len({g["initialization"][init] for g in group}) == 1
    counts, error = trace_checks(raw)
    lock = load(OUT / "confirmation_lock.json")
    expected = [
        "-".join([s["route"], "timed", s["scene"], s["method"], str(s["seed"])])
        for s in lock["matrix"]["timed"]
    ]
    log = ROOT / "cache/core_v4/confirm.log"
    actual = (
        [
            r.split()[0]
            for r in log.read_text().splitlines()
            if "-timed-" in r and " COMPLETE auc=" in r
        ]
        if log.exists()
        else expected
    )
    assert expected == actual
    prior_log = ROOT / "cache/core_v4/confirm_before_dispatch_repair.log"
    if prior_log.exists():
        logged = [
            r.split()[0]
            for r in prior_log.read_text().splitlines()
            if "-timed-" in r and " COMPLETE auc=" in r
        ]
        expected_unaffected = [
            r for r in expected if not r.startswith("interruption_probe")
        ]
        assert expected_unaffected == [
            r for r in logged if not r.startswith("interruption_probe")
        ]
    repair_replay = 0
    for path in (OUT / "superseded_fixed_dispatch").glob(
        "interruption_probe-confirm-*.json"
    ):
        before = load(path)
        key = tuple(
            before["config"][k] for k in ("route", "scene", "phase", "method", "seed")
        )
        now = lookup[key]
        points = [(r["cost"], r["return"]) for r in now["curve"]]
        if key[3] == "best_fixed":
            assert len({v for cost, v in points}) == 1
            continue
        assert points == [(r["cost"], r["return"]) for r in before["curve"]]
        repair_replay += 1
    for r in raw:
        b = r["config"]["seconds"]
        if not b:
            continue
        times = [x["online_seconds"] for x in r["curve"]] + [b]
        expected_auc = (
            sum(
                x["return"] * (times[i + 1] - times[i])
                for i, x in enumerate(r["curve"])
            )
            / b
        )
        assert r["cutoff"]["last_available"] <= b and math.isclose(
            r["auc"], expected_auc, abs_tol=1e-12
        )
    for name in (
        "protocol_lock",
        "confirmation_lock",
        "decision",
        "mathematical_checks",
        "source_audit",
    ):
        assert (OUT / (name + ".json")).stat().st_size
    with (OUT / "failed_or_not_run.csv").open() as handle:
        notes = Counter(r["status"] for r in csv.DictReader(handle))
    result = dict(
        status="PASS"
        if not counts.get("archived_local_traces_unavailable")
        else "PASS_METRICS_AND_AVAILABLE_TRACES",
        runs=len(raw),
        pairs=len(stats),
        timed_runs=len(expected),
        order_verified_from_original_log=log.exists(),
        prior_order_rechecked=prior_log.exists(),
        unchanged_R2_fixed_interaction_curves_replayed=repair_replay,
        checks=counts,
        max_propensity_error=error,
        notes=dict(notes),
        independent_transport_variants=independent_transport_diagnostics(),
    )
    write(OUT / "independent_verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
