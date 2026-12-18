"""Corrected operator selection on disjoint sequences of real attempts."""

import numpy as np
from scipy.stats import binomtest

from .worlds import actor, agent, evolution, paired_rows, tasks, transfer_report


def corrected(gains, n):
    a = np.asarray(gains)
    nonzero = int((a != 0).sum())
    if not nonzero:
        return 1.0
    return min(
        1.0,
        float(binomtest(int((a > 0).sum()), nonzero, 0.5, alternative="greater").pvalue)
        * n,
    )


def purge(records, seen, gap):
    return [
        g
        for i, g in enumerate(records)
        if i >= gap and (g.parent.name, g.parent.parent.name) not in seen
    ]


def panel(j):
    spec = j.spec
    full = spec["full"]
    names = [full, *spec["controls"], *spec["ablations"]]
    train = evolution("train")[: 40 if j.split == "dev" else 120]
    validation = evolution("valid_train")
    testing = tasks(j)
    gap = [1, 3, 3][j.rev]
    width = len(validation) // j.k
    history = {n: [] for n in names}
    operators = {n: (0, 0) for n in names}
    templates = [
        "Identify a specific failed step and propose an alternative.",
        "Find missing preconditions and repair the plan in execution order.",
        "Detect repeated actions and choose a new route.",
    ]
    diagnostics = []
    with agent(j) as a:
        records = [a.episode(g, logging=True) for g in train]
        qs = [
            actor.Attribution(records, j.seed, i)
            for i in ([0, 1, 2] if j.rev < 2 else [2, 1, 0])
        ]

        def attempt(game, method, op, tag):
            initial = a.episode(game)
            if initial["won"]:
                return 0
            e = initial
            notes = []
            for r in range(1, 6):
                if method != "ReAct":
                    if method in ("Reflexion", "Retroformer"):
                        idx = None
                    else:
                        idx, diag = qs[op[1]].rank(
                            e,
                            "Outcome-Only" if method == "Outcome-Only" else actor.FULL,
                        )
                        if method == full:
                            diagnostics.append(diag)
                    prompt = templates[op[0]] + " " + actor.old.advice_prompt(e, idx)
                    text = a.describe(prompt, (tag, r))
                    notes.append(text)
                e = a.episode(game, "\n".join(notes[-3:]), r % 4)
                if e["won"]:
                    return r
            return 6

        # Fine-tune the retrospective adapter on strict retry pairs, with the actor fixed at deployment.
        from peft import LoraConfig, get_peft_model

        net = get_peft_model(
            a.net,
            LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        ).eval()
        a.net = net
        pairs = []
        with net.disable_adapter():
            for i, e in enumerate(records):
                if e["won"]:
                    continue
                prompt = actor.old.advice_prompt(e)
                choices = [a.describe(prompt, ("pair", i, t)) for t in range(3)]
                ranked = sorted((a.episode(train[i], c)["won"], c) for c in choices)
                if ranked[-1][0] > ranked[0][0]:
                    pairs.append((prompt, ranked[-1][1], ranked[0][1]))
        if pairs:
            actor.old.train_adapter(net, a.tok, pairs, j.common / "reflection", j.seed)
        # Cache keys separate learned critiques from frozen critiques.
        original = a.describe

        def critic(prompt, label, limit=48):
            if current[0] in ("ReAct", "Reflexion"):
                with net.disable_adapter():
                    return original(prompt, ("base", label), limit)
            return original(prompt, ("adapted", label), limit)

        a.describe = critic
        current = [""]
        act = a.episode

        def greedy(*args, **kwargs):
            with net.disable_adapter():
                return act(*args, **kwargs)

        a.episode = greedy
        seen = {(g.parent.name, g.parent.parent.name) for g in train}
        for k in range(j.k):
            block = purge(validation[k * width : (k + 1) * width], seen, gap)
            if len(block) < 12:
                raise ValueError("insufficient separate games")
            seen.update((g.parent.name, g.parent.parent.name) for g in block)
            for n in [full, "Greedy Meta-Reflector", "No-Correction"]:
                current[0] = n
                op = operators[n]
                proposal = a.choose(
                    "Improve the reflection rule based on this history "
                    + str(history[n][-2:]),
                    templates,
                )
                direction = 1 if j.rev < 2 else -1
                candidates = [
                    op,
                    ((proposal + 1) % 3, (op[1] + direction) % 3),
                    (proposal, (op[1] + 2 * direction) % 3),
                ]
                batch = train[: len(block)] if n == "Greedy Meta-Reflector" else block
                data = np.array(
                    [
                        [
                            float(attempt(g, n, o, ("validation", k, i)) < 6) / 6
                            for o in candidates
                        ]
                        for i, g in enumerate(batch)
                    ]
                )
                best = 1 + int(data[:, 1:].mean(0).argmax())
                diff = data[:, best] - data[:, 0]
                p = corrected(diff, 2 * j.k * 3)
                accept = bool(diff.mean() > 0 and (n != full or p < 0.05))
                if accept:
                    operators[n] = candidates[best]
                history[n].append(
                    {
                        "k": k,
                        "n": len(batch),
                        "selection": "fit"
                        if n == "Greedy Meta-Reflector"
                        else "validation",
                        "adjusted_p": p,
                        "gain": float(diff.mean()),
                        "accepted": accept,
                        "proposal": candidates[best],
                    }
                )
        values = {n: [] for n in names}
        for n in names:
            current[0] = n
            for i, g in enumerate(testing):
                first = attempt(g, n, operators[n], ("transfer", i))
                values[n].append(
                    {"sr5": float(first < 6), "gain_rate": float(0 < first < 6) / 6}
                )
    active = {
        "overlap": any(x["ess"] > 0 for x in diagnostics),
        "shrinkage": any(0 < x["shrinkage"] < 1 for x in diagnostics),
        "exclusions": gap > 0,
        "corrections": any(0 < x["adjusted_p"] <= 1 for x in history[full]),
        "proposals": any(x["accepted"] for x in history[full]),
    }
    return paired_rows(
        names,
        spec["metrics"],
        values,
        [g.parent.name for g in testing],
        active,
        {
            "history": history,
            "retry_pairs": len(pairs),
            "reserved_families": transfer_report(testing, values, "sr5")
            if j.split == "test"
            else None,
        },
        [] if pairs else ["no reward-ranked training pairs"],
    )
