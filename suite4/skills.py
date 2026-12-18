from importlib import import_module

import numpy as np

from .core import digest
from .worlds import agent, paired_rows

m = import_module("15_MICRO_SKILL_RSI.method")
env = import_module("15_MICRO_SKILL_RSI.env_data")
baseline = import_module("15_MICRO_SKILL_RSI.baseline")


def panel(j):
    names = baseline.methods()
    full = names[0]
    train, probes, transfer = env.split(j)
    cap = 384
    limit = 180.0
    values = {n: [] for n in names}
    records = []
    events = []
    memory = {n: [] for n in names}
    with agent(j) as a:

        def duration(text):
            if not text:
                return 0.0
            return j.cached(
                j.common / "timing" / (digest(text) + ".json"),
                lambda: float(np.median([env.latency(a, text) for _ in range(5)])),
            )

        def encode(indices):
            return "\n".join(records[i]["text"] for i in indices)

        before = np.array([a.episode(g)["won"] for g in probes], float)
        for k, g in enumerate(train):
            e = a.episode(g, encode(memory[full]))
            prompt = (
                "Extract a short reusable household procedure from this actual attempt. Include its triggering condition and a recovery step. "
                + e["goal"]
                + " "
                + str([t["action"] for t in e["steps"]])
                + f" Success {e['won']}."
            )
            note = a.describe(prompt, ("skill", k))
            if not note:
                continue
            after = np.array([a.episode(p, note)["won"] for p in probes], float)
            records.append(
                {
                    "text": note,
                    "failure": 1 - after,
                    "gain": float((after - before).mean()),
                    "ms": duration(note),
                    "tokens": a.tokens(note + "\n"),
                }
            )
            for n in names:
                if n == "No-Skill ReAct":
                    continue
                if n == "Voyager Append-Only":
                    idx = list(range(len(records)))
                elif n == "Reflexion":
                    idx = [len(records) - 1]
                elif n == "AutoSkill":
                    idx = memory[n].copy()
                    words = set(note.lower().split())
                    for i in list(idx):
                        prev = set(records[i]["text"].lower().split())
                        if (
                            len(words & prev) / max(len(words | prev), 1) > 0.45
                            and records[i]["gain"] <= records[-1]["gain"]
                        ):
                            idx.remove(i)
                    if records[-1]["gain"] >= 0:
                        idx.append(len(records) - 1)
                else:
                    idx = m.select(records, n, j.rev, cap, limit)
                while idx and a.tokens(encode(idx)) > cap:
                    idx = idx[1:] if n in baseline.CONTROLS else idx[:-1]
                if n not in baseline.CONTROLS and n != "No-Latency-Budget":
                    while idx and duration(encode(idx)) > limit:
                        idx = idx[:-1]
                memory[n] = idx
            events.append(
                {
                    "round": k,
                    "size": len(memory[full]),
                    "tokens": a.tokens(encode(memory[full])),
                    "ms": duration(encode(memory[full])),
                    "admitted": memory[full].copy(),
                }
            )
        for n in names:
            bundle = encode(memory[n])
            for g in transfer:
                latency = (
                    j.cached(
                        j.folder / "transfer_time" / n / (digest(str(g)) + ".json"),
                        lambda bundle=bundle: env.latency(a, bundle),
                    )
                    if bundle
                    else 0.0
                )
                e = a.episode(g, bundle)
                values[n].append(
                    {
                        "success": int(e["won"]),
                        "context_tokens": a.tokens(bundle),
                        "latency_ms": latency,
                    }
                )
    h = [r for r in records if r["gain"] > 0]
    active = {
        "rounds": len(events) >= 50,
        "consolidation": bool(memory[full]) and len(memory[full]) < len(records),
        "correlation": any(
            m.redundancy(x["failure"], y["failure"]) > 0
            for i, x in enumerate(h)
            for y in h[:i]
        ),
        "latency": all(e["ms"] <= limit for e in events)
        and any(e["ms"] > 0 for e in events),
        "token_cap": all(e["tokens"] <= cap for e in events),
    }
    return paired_rows(
        names,
        j.spec["metrics"],
        values,
        [g.parent.name for g in transfer],
        active,
        {
            "history": events,
            "skills": len(records),
            "context_limit": cap,
            "latency_limit_ms": limit,
        },
        []
        if np.percentile([v["latency_ms"] for v in values[full]], 95) <= limit
        else ["latency"],
    )
