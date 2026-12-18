"""Model-selected typed planner instructions. Generated text never becomes executable Python."""

from importlib import import_module

import numpy as np

from .worlds import agent, kitchen_policy, paired_rows, risk, transfer_report

m = import_module("11_CERT_RSI.method")
env = import_module("11_CERT_RSI.env_data")
baseline = import_module("11_CERT_RSI.baseline")

OPS = [
    "use route with original action order",
    "use route with next action prompt",
    "use route with stepwise prompt",
    "use route with observation prompt",
    "reflect on later failures",
    "retrieve the last successful skill",
]


def edit(a, current, trace, k, i):
    choice = a.choose(
        f"Edit this planner {current} to improve transfer. Feedback {trace}. Candidate {i}. Select a routing instruction.",
        OPS,
    )
    route, reflect, skill = current
    if choice < 4:
        route = choice
    elif choice == 4:
        reflect = 1 - reflect
    else:
        skill = 1 - skill
    # A repeated proposal is replaced by the next legal routing opcode.
    if (route, reflect, skill) == current:
        route = (route + i + 1) % 4
    return route, reflect, skill


def observe(a, j, program, game, layout, seed, skill):
    route, reflect, retrieve = program
    memory = skill if retrieve else ""
    first = a.episode(game, memory, route)
    if not first["won"]:
        if reflect:
            memory = a.describe(
                "Review the failed plan and propose a repair. "
                + first["goal"]
                + str([s["action"] for s in first["steps"]]),
                ("repair", seed),
            )
        last = a.episode(game, memory, (route + 1) % 4)
    else:
        last = first
    partner = kitchen_policy(j, layout, seed, route)
    return [[int(last["won"]), risk(last)], [partner["success"], partner["risk"]]]


def panel(j):
    names = baseline.methods()
    full = names[0]
    fit, cert, transfer = env.split(j)
    programs = {n: (0, int(n == "Reflexion"), int(n == "AutoSkill")) for n in names}
    history = {n: [] for n in names}
    skill = ""
    families = ["cramped_room", "coordination_ring", "asymmetric_advantages"]
    with agent(j) as a:
        for k in range(j.k):
            train = fit[12 * k : 12 * (k + 1)]
            validation = cert[16 * k : 16 * (k + 1)]
            examples = [a.episode(g) for g in train[:3]]
            successes = [e for e in examples if e["won"]]
            if successes and not skill:
                skill = a.describe(
                    "Summarize a reusable successful action sequence. "
                    + str([x["action"] for x in successes[0]["steps"]]),
                    ("skill", k),
                )
            for n in [full, "Greedy Uncertified DGM", *j.spec["ablations"]]:
                current = programs[n]
                trace = history[n][-1] if history[n] else [e["won"] for e in examples]
                candidates = [
                    current,
                    *[edit(a, current, trace, k, i) for i in range(3)],
                ]

                def evaluate(batch, options, tag, k=k, skill=skill):
                    return np.array(
                        [
                            [
                                observe(
                                    a,
                                    j,
                                    p,
                                    g,
                                    families[(k + t) % 2]
                                    if tag == "fit"
                                    else families[2],
                                    j.rng(tag, k, t),
                                    skill,
                                )
                                for p in options
                            ]
                            for t, g in enumerate(batch)
                        ],
                        float,
                    )

                train_score = evaluate(train, candidates, "fit").mean(2)[:, :, 0]
                i = 1 + int(np.argmax(train_score[:, 1:].mean(0)))
                pbo = m.instability(train_score, 6 if j.rev == 2 else 4)
                held = evaluate(validation, [current, candidates[i]], "check").mean(2)
                delta = held[:, 1, 0] - held[:, 0, 0]
                harm = held[:, 1, 1] - held[:, 0, 1]
                accepted = m.accept(delta, harm, pbo, j.k, j.rev, n)
                if n == "Greedy Uncertified DGM":
                    accepted = bool(train_score[:, i].mean() > train_score[:, 0].mean())
                if accepted:
                    programs[n] = candidates[i]
                history[n].append(
                    {
                        "k": k,
                        "opcodes": candidates[i],
                        "accepted": accepted,
                        "instability": pbo,
                        "success_gain": float(delta.mean()),
                        "safety_change": float(harm.mean()),
                        "evidence": float(m.evidence(delta)[-1]),
                    }
                )
        values = {n: [] for n in names}
        ids = []
        for t, g in enumerate(transfer):
            for n in names:
                values[n].extend(
                    [
                        {"success": s, "risk": r}
                        for s, r in observe(
                            a,
                            j,
                            programs[n],
                            g,
                            ["counter_circuit", "forced_coordination"][t % 2],
                            j.rng("final", t),
                            skill,
                        )
                    ]
                )
            ids.extend([str(g.parent.name)] * 2)
    h = history[full]
    return paired_rows(
        names,
        j.spec["metrics"],
        values,
        ids,
        {
            "rewrites": any(x["accepted"] for x in h),
            "matched": len(h) == j.k,
            "evidence": any(x["evidence"] != 1 for x in h),
            "partitions": all(0 <= x["instability"] <= 1 for x in h),
            "safety": all(not x["accepted"] or x["safety_change"] < 0 for x in h),
        },
        {
            "history": history,
            "reserved_families": transfer_report(transfer, values, "success", 2)
            if j.split == "test"
            else None,
        },
    )
