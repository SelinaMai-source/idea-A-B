from importlib import import_module

import numpy as np

from .worlds import actor, agent, paired_rows, tasks

m = import_module("12_COEVOL_VERIF.method")
env = import_module("12_COEVOL_VERIF.env_data")
baseline = import_module("12_COEVOL_VERIF.baseline")


def panel(j):
    names = baseline.methods()
    values = {n: [] for n in names}
    logs = {}
    full = names[0]
    world = env.World(env.TASKS[0])
    train = actor.old.games("train")
    test = tasks(j)
    scale = [1.0, 1.5, 1.0][j.rev]

    def collect(a, games, policy, step):
        rows = []
        for i, g in enumerate(games):
            rows.append(env.household(a, g, int(policy[0])))
            rows.append(
                env.control_episode(
                    j, world, int(policy[1]), j.rng("controller", step, i)
                )
            )
        return np.asarray([u["x"] for u in rows]), np.asarray([u["y"] for u in rows])

    try:
        with agent(j) as a:
            # One uniformly chosen audit per ten trajectories in an initial block.
            warm = [
                collect(a, train[q * 10 : (q + 1) * 10], [q, q], -q - 1)
                for q in range(3)
            ]
            x0 = np.vstack([w[0] for w in warm])
            y0 = np.hstack([w[1] for w in warm])
            audited = np.random.default_rng(j.seed).choice(len(x0), 6, replace=False)
            for name in names:
                x = x0[audited].copy()
                y = y0[audited].copy()
                events = []
                policy = np.zeros(2, dtype=int)
                observed = 6
                for step in range(j.k):
                    # Select from candidates using predicted scores only. Labels remain inaccessible to this choice.
                    proposal = []
                    for domain in (0, 1):
                        means = []
                        for strategy in range(3):
                            group = x0[
                                (x0[:, 0] == domain)
                                & (np.isclose(x0[:, 1], (strategy - 1) / 2))
                            ]
                            means.append(
                                m.assignment(
                                    m.ensemble(x, y, group, j.rng("fit", step)),
                                    name,
                                    scale,
                                ).mean()
                            )
                        # Exploration rotates the less confident strategy on alternate updates.
                        policy[domain] = (
                            int(np.argmax(means))
                            if step % 3 != 2
                            else int(np.argsort(means)[-2])
                        )
                        proposal.append(means)
                    start = 30 + 20 * step
                    z, labels = collect(a, train[start : start + 20], policy, step)
                    p = m.ensemble(x, y, z, j.rng("fit", step))
                    selected = m.select(p, name, len(z) // 10, j.rev)
                    predicted = m.assignment(p, name, scale) >= 0.5
                    rejected = sum(int(not predicted[k]) for k in selected)
                    observed += len(selected)
                    if observed > (60 + 40 * (step + 1)) // 10:
                        raise ValueError("audit excess")
                    events.append(
                        {
                            "policy": policy.tolist(),
                            "scores": proposal,
                            "accepted": len(selected) - rejected,
                            "rejected": rejected,
                            "audits": observed,
                            "uncertain": float(p.std(0).mean()),
                            "rescues": int(
                                sum(labels[k] for k in selected if not predicted[k])
                            ),
                        }
                    )
                    if selected:
                        x = np.vstack([x, z[selected]])
                        y = np.r_[y, labels[selected]]
                    x0 = np.vstack([x0, z])
                z, labels = collect(a, test, policy, "transfer")
                pred = (
                    m.assignment(m.ensemble(x, y, z, j.rng("final")), name, scale)
                    >= 0.5
                )
                for label, yes in zip(labels, pred, strict=True):
                    values[name].append(
                        {
                            "success": float(label),
                            "false_negative": float(label and not yes)
                            / max(1 / len(labels), labels.mean()),
                            "false_positive": float(not label and yes)
                            / max(1 / len(labels), 1 - labels.mean()),
                        }
                    )
                logs[name] = {
                    "training": events,
                    "positives": int(labels.sum()),
                    "negatives": int(len(labels) - labels.sum()),
                }
                x0 = x0[:60]
    finally:
        world.close()
    h = logs[full]["training"]
    active = {
        "accepted": any(e["accepted"] for e in h),
        "rejected": any(e["rejected"] for e in h),
        "ensemble": any(e["uncertain"] > 0 for e in h),
        "policy_updates": len({tuple(e["policy"]) for e in h}) > 1,
        "audit_limit": h[-1]["audits"] <= (60 + 40 * j.k) // 10,
    }
    return paired_rows(
        names,
        j.spec["metrics"],
        values,
        [g.parent.name for g in test for domain in range(2)],
        active,
        logs,
        []
        if all(v["positives"] and v["negatives"] for v in logs.values())
        else ["missing outcome class"],
    )
