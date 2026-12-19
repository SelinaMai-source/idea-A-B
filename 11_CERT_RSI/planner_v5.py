"""Typed planner evolution with disjoint fitting, certification and transfer."""

from collections import Counter
from functools import partial

import numpy as np

from suite4.certify import OPS, observe
from suite4.core import digest
from suite4.worlds import agent, family, paired_rows

from .env_v5 import split
from .method_v5 import gate, minimum_wins, select

FIXED = "Fixed ReAct"
GREEDY = "Greedy Uncertified DGM"
DOMAINS = ("alfworld", "overcooked")
FIT_LAYOUTS = ("cramped_room", "coordination_ring")
CERT_LAYOUT = "asymmetric_advantages"
TRANSFER = {"dev": "counter_circuit", "test": "forced_coordination"}


def legal(current, visited, has_skill):
    """Each edge changes exactly one instruction. Never replace an edit silently."""
    route, reflect, retrieve = current
    changes = [(r, reflect, retrieve) for r in range(4)]
    changes += [(route, 1 - reflect, retrieve), (route, reflect, 1 - retrieve)]
    labels = list(OPS)
    if reflect:
        labels[4] = "disable failure reflection"
    if retrieve:
        labels[5] = "disable skill retrieval"
    return [
        (label, p)
        for label, p in zip(labels, changes, strict=True)
        if p != current and p not in visited and (has_skill or not p[2])
    ]


def propose(a, j, current, visited, skill, feedback):
    remaining = legal(current, visited, bool(skill))
    chosen = []
    for _ in range(min(j.spec["candidates"], len(remaining))):
        prompt = (
            f"Improve the planner {current} (route, reflection, retrieval) "
            f"with one legal change. Fit feedback {feedback}. "
            "Choose a new route or toggle the specified module. "
            f"Already proposed {chosen}."
        )
        labels = [f"{name} -> {p}" for name, p in remaining]
        index = a.choose(prompt, labels) if len(labels) > 1 else 0
        _, change = remaining.pop(index)
        chosen.append(change)
    return chosen


def evaluate(a, j, programs, games, phase, k, skill):
    """Axes are program, matched pair, domain and outcome (success, risk)."""
    trials = []
    for t, game in enumerate(games):
        if phase == "fit":
            layout = FIT_LAYOUTS[(k + t) % len(FIT_LAYOUTS)]
        elif phase == "cert":
            layout = CERT_LAYOUT
        elif phase == "transfer":
            layout = TRANSFER[j.split]
        else:
            raise ValueError("unknown planner phase")
        trials.append((game, layout, j.rng("planner-v5", phase, j.rev, k, t)))

    def matched(program):
        # Individual ALFWorld steps and kitchen episodes already checkpoint
        # inside observe. Group results also memoize identical method arms.
        memory = skill if program[2] else ""
        key = digest(repr((program, trials, memory)))
        path = j.folder / "paired" / phase / f"{key}.json"
        return j.cached(
            path,
            lambda: [observe(a, j, program, g, l, s, memory) for g, l, s in trials],
        )

    values = np.array([matched(p) for p in programs], float)
    if values.shape != (len(programs), len(games), 2, 2) or not np.all(
        (values >= 0) & (values <= 1)
    ):
        raise ValueError("incomplete or invalid paired observations")
    return values


def fit_skill(a, games, k):
    """Use the first observed fit win, freezing its summary thereafter."""
    for game in games:
        ep = a.episode(game)
        if ep["won"]:
            text = a.describe(
                "Summarize a reusable successful action sequence. "
                + str([x["action"] for x in ep["steps"]]),
                ("planner-v5-skill", k),
            )
            if text.strip():
                return text.strip()
    return ""


def review(name, j, fit_values, held, selection):
    """Use all held observations for diagnostics, even after first crossing."""
    change = held[1] - held[0]
    success = change[:, :, 0].ravel()
    risk = change[:, :, 1].ravel()
    mode = "Greedy" if name == GREEDY else name
    horizon = 2 * j.spec["cert_per_round"]
    if len(success) != horizon or not np.isin(success, [-1.0, 0.0, 1.0]).all():
        raise ValueError("certification must contain the registered binary pairs")
    decision = gate(mode, success, risk, j.k, selection, planned_horizon=horizon)
    gains = change.mean(axis=0)
    harm = bool(np.any(gains[:, 1] > 0))
    accepted = bool(decision["accepted"]) and (name == GREEDY or not harm)
    return {
        "accepted": accepted,
        "harmful": harm or decision["success_gain"] < 0,
        "blocked_by_domain_risk": harm and name != GREEDY,
        "gate": decision,
        "fit": fit_values.mean(axis=1).tolist(),
        "selection": selection,
        "held_differences": change.tolist(),
        "domain_gains": {
            key: {"success": float(v[0]), "risk": float(v[1])}
            for key, v in zip(DOMAINS, gains, strict=True)
        },
        "changed_successes": int(np.count_nonzero(success)),
        "fit_gain": float(selection["fit_gain"]),
    }


def generation(a, j, name, k, visited, skill, train, cert, feedback):
    current = visited[-1]
    edits = propose(a, j, current, visited, skill, feedback)
    if not edits:
        return {"round": k, "accepted": False, "reason": "no unvisited legal edits"}
    options = [current, *edits]
    fit = evaluate(a, j, options, train, "fit", k, skill)
    # Keep the two tasks in each fit pair together for every symmetric split.
    outcomes = fit[:, :, :, 0].mean(2)
    mode = "Greedy" if name == GREEDY else name
    selection = select(
        outcomes[1:],
        outcomes[0],
        mode,
        blocks=[4, 4, 8][j.rev],
        cutoff=[0.5, 0.33, 0.5][j.rev],
    )
    candidate = edits[selection["index"]]
    held = evaluate(a, j, [current, candidate], cert, "cert", k, skill)
    audit = review(name, j, fit, held, selection)
    return {
        "round": k,
        "incumbent": current,
        "proposals": edits,
        "candidate": candidate,
        **audit,
    }


def compare(transfer, full, comparators):
    """Require strict pooled improvements and check each domain separately."""
    errors = []
    for other in comparators:
        diff = (transfer[full] - transfer[other]).mean(0) * np.array([1.0, -1.0])
        for i, metric in enumerate(("success", "risk")):
            if diff[:, i].mean() <= 1e-12:
                errors.append(f"No strict {metric} gain against {other}")
            for d, label in enumerate(DOMAINS):
                if other.startswith("No-") and diff[d, i] < -1e-12:
                    errors.append(f"{label} {metric} reversal against {other}")
    return errors


def panel(j):
    spec = j.spec
    full = spec["full"]
    names = [full, *spec["controls"], *spec["ablations"]]
    changing = [full, GREEDY, *spec["ablations"]]
    fit, cert, transfer = split(j)
    nf, nc = spec["fit_per_round"], spec["cert_per_round"]
    if 2 * nc < minimum_wins(j.k, planned_horizon=2 * nc):
        raise ValueError("certification too short for any crossing")
    all_games = fit + cert + transfer
    if (
        len(fit) != nf * j.k
        or len(cert) != nc * j.k
        or not transfer
        or len({str(g) for g in all_games}) != len(all_games)
        or {family(g) for g in fit + cert} & {family(g) for g in transfer}
    ):
        raise ValueError("planner split isolation")
    visited = {n: [(0, int(n == "Reflexion"), int(n == "AutoSkill"))] for n in names}
    history = {n: [] for n in changing}
    skill = ""
    with agent(j) as a:
        for k in range(j.k):
            train = fit[k * nf : (k + 1) * nf]
            held = cert[k * nc : (k + 1) * nc]
            if not skill:
                skill = fit_skill(a, train, k)
            feedback = [int(a.episode(game)["won"]) for game in train[:3]]
            for number, name in enumerate(changing):
                log = history[name]
                message = {"recent_fit_wins": feedback}
                if log and "fit" in log[-1]:
                    previous = log[-1]
                    message["previous_fit_programs"] = [
                        previous["incumbent"],
                        *previous["proposals"],
                    ]
                    message["ALF_and_kitchen_success_risk"] = previous["fit"]
                # Proposal feedback is restricted to fitting data, never held traces.
                checkpoint = j.folder / "planner" / f"round-{k}-method-{number}.json"
                entry = j.cached(
                    checkpoint,
                    partial(
                        generation,
                        a,
                        j,
                        name,
                        k,
                        visited[name],
                        skill,
                        train,
                        held,
                        message,
                    ),
                )
                if entry["accepted"]:
                    change = tuple(entry["candidate"])
                    if (
                        tuple(entry["incumbent"]) != visited[name][-1]
                        or change in visited[name]
                    ):
                        raise ValueError("invalid certified lineage")
                    visited[name].append(change)
                log.append(entry)
                print("planner", j.seed, j.rev, k, name, entry["accepted"], flush=True)
        programs = [visited[n][-1] for n in names]
        transfer_values = evaluate(a, j, programs, transfer, "transfer", j.k, skill)
    by_method = dict(zip(names, transfer_values, strict=True))
    values = {
        n: [{"success": s, "risk": r} for s, r in v.reshape(-1, 2)]
        for n, v in by_method.items()
    }
    domain = {
        d: {
            n: {"success": float(v[:, i, 0].mean()), "risk": float(v[:, i, 1].mean())}
            for n, v in by_method.items()
        }
        for i, d in enumerate(DOMAINS)
    }
    ids = [j.rng("game-v5", str(g)) for g in transfer for _ in DOMAINS]
    rounds = history[full]
    examined = [r for r in rounds if "gate" in r]
    accepted = [r for r in examined if r["accepted"]]
    effective = {
        tuple(r["candidate"])
        for r in accepted
        if r["changed_successes"] > 0 and r["candidate"] != r["incumbent"]
    }
    active = {
        "rewrites": len(effective) >= 2,
        "matched": len(examined) == j.k
        and all(len(r["held_differences"]) == nc for r in examined),
        "evidence": bool(accepted) and all(r["gate"]["crossed"] for r in accepted),
        "partitions": bool(examined)
        and all(0 <= r["selection"]["instability"] <= 1 for r in examined),
        "safety": all(not r["harmful"] for r in accepted),
    }
    # An edit can improve on fit but fail on fresh pairs even when the
    # candidate is not harmful on average. Distinguish ties and regressions.
    rejected_fit_wins = [
        r
        for r in examined
        if r["fit_gain"] > 0
        and not r["accepted"]
        and (r["gate"]["success_gain"] <= 0 or r["harmful"])
    ]
    details = {
        "rejected_fit_wins": len(rejected_fit_wins),
        "history": history,
        "accepted_programs": visited,
        "effective_rewrites": len(effective),
        "harmful_rejected": sum(
            int(r["harmful"] and not r["accepted"]) for r in examined
        ),
        "transfer": domain,
        "reserved_families": dict(Counter(family(g) for g in transfer)),
        "transfer_layout": TRANSFER[j.split],
        "planned_binary_pairs": 2 * nc,
        "fit_game_pairs_per_round": nf,
        "cert_game_pairs_per_round": nc,
        "fit_layouts": FIT_LAYOUTS,
        "cert_layout": CERT_LAYOUT,
        "paired_transfer_games": len(transfer),
        "skill_available": bool(skill),
    }
    errors = compare(by_method, full, [FIXED, GREEDY, *spec["ablations"]])
    if not skill:
        errors.append("no successful fit skill for the AutoSkill comparison")
    return paired_rows(names, spec["metrics"], values, ids, active, details, errors)
