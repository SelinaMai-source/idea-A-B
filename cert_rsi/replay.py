"""Replay a frozen fit search without accessing transfer tasks.

Every admission policy sees the same proposal batch, with its own deployed
incumbent and rejection history. All fit choices for a round are fixed before
any certification observations from that round are requested. The caller must
persist and verify the complete returned table before opening transfer data.
"""

from . import policy

RULES = tuple(name for name in policy.METHODS if name not in ("Base", "Greedy"))
PATHS = ("Original", *RULES)


class _Panels:
    """Read only fit and the assigned fresh certification block, with local memoization."""

    def __init__(self, archive, fetch):
        self.fetch = fetch
        self.parts = {"fit", *(f"cert-{k}" for k in range(len(archive["rounds"])))}
        self.cache = {}
        self.ids = {}
        if archive.get("fit_tasks"):
            self.register("fit", tuple(archive["fit_tasks"]))

    def register(self, part, ids):
        if part in self.ids:
            if self.ids[part] != ids:
                raise ValueError("task panel changed")
            return
        if len(set(ids)) != len(ids) or any(
            set(ids).intersection(other) for other in self.ids.values()
        ):
            raise ValueError("reused task in fit or certification")
        self.ids[part] = ids

    def read(self, ident, part):
        if part not in self.parts:
            raise ValueError("unregistered replay panel")
        key = (ident, part)
        if key not in self.cache:
            rows = self.fetch(ident, part)
            if not rows:
                raise ValueError("empty replay panel")
            if part != "fit" and len(rows) != policy.HORIZON:
                raise ValueError("incomplete certification block")
            for field in ("task_id", "problem_id", "qid", "id"):
                if field in rows[0]:
                    self.register(part, tuple(row[field] for row in rows))
                    break
            # Never copy model answers, task text or hidden checks to decisions.
            self.cache[key] = [
                {k: row[k] for k in ("passed", "risk", "tokens")} for row in rows
            ]
        return self.cache[key]


def _record(k, incumbent, fit, cert, accepted, tokens, rejected):
    return {
        "round": k,
        "incumbent": incumbent,
        "choice": fit["choice"],
        "selected": fit["choice"] if accepted else incumbent,
        "accepted": accepted,
        "fit": fit,
        "cert": cert,
        "cert_tokens": tokens,
        "rejected": sorted(rejected),
    }


def replay(archive, fetch) -> dict[str, list[dict]]:
    """Return six deployment paths. Token charges include both sides of every logical pair."""
    rounds = archive["rounds"]
    horizon = len(rounds)
    if horizon < 1 or horizon > 10:
        raise ValueError("expected one to ten rounds")
    first = rounds[0]["incumbent"]
    paths = {name: [] for name in PATHS}
    deployed = dict.fromkeys(PATHS, first)
    rejected = {name: set() for name in RULES}
    panels = _Panels(archive, fetch)
    for k, batch in enumerate(rounds, 1):
        old = batch["incumbent"]
        if batch["round"] != k or old != deployed["Original"]:
            raise ValueError("broken frozen search path")
        available = {p["id"]: p for p in batch["candidates"] if p.get("valid", True)}
        selected = batch["selected"]
        if selected != old and selected not in available:
            raise ValueError("frozen winner is not a valid proposal")
        scores = {key: panels.read(key, "fit") for key in available}
        old_fit = panels.read(old, "fit")
        baseline = sum(int(row["passed"]) for row in old_fit) / len(old_fit)
        gains = {
            key: sum(int(row["passed"]) for row in rows) / len(rows) - baseline
            for key, rows in scores.items()
        }
        original_fit = {
            "method": "Original",
            "choice": selected if selected != old else None,
            "fit_gain": gains.get(selected, 0.0),
            "reason": "frozen search selection",
            "candidates": {key: {"fit_gain": g} for key, g in gains.items()},
        }
        paths["Original"].append(
            _record(
                k,
                old,
                original_fit,
                {"evaluated": False, "reason": "frozen search"},
                selected != old,
                0,
                (),
            )
        )
        deployed["Original"] = selected

        # No policy may use the response of a different policy on this block
        # to pick a different edit. Rejections are private to each path.
        choices = {}
        for name in RULES:
            incumbent = deployed[name]
            eligible = {
                i: rows
                for i, rows in scores.items()
                if i != incumbent and i not in rejected[name]
            }
            choices[name] = policy.select(name, panels.read(incumbent, "fit"), eligible)
            choices[name]["excluded_rejections"] = sorted(
                rejected[name].intersection(scores)
            )
        part = f"cert-{k - 1}"
        for name in RULES:
            incumbent = deployed[name]
            fit = choices[name]
            choice = fit["choice"]
            if choice is None:
                accepted = False
                tokens = 0
                cert = {"evaluated": False, "reason": "no eligible fit edit"}
            else:
                left = panels.read(incumbent, part)
                right = panels.read(choice, part)
                cert = {"evaluated": True, **policy.decide(name, left, right, horizon)}
                accepted = cert["accepted"]
                tokens = sum(
                    int(row["tokens"]) for side in (left, right) for row in side
                )
            entry = _record(k, incumbent, fit, cert, accepted, tokens, rejected[name])
            paths[name].append(entry)
            deployed[name] = entry["selected"]
            if choice is not None and not accepted:
                rejected[name].add(choice)
    if archive.get("final", deployed["Original"]) != deployed["Original"]:
        raise ValueError("frozen endpoint changed")
    return paths


def replay_null(decisions, fetch, *, seed=17, draws=1000):
    """Use the earliest scheduled pair, breaking ties by fixed policy priority.

    The diagnostic chooses by fit decisions alone. It is conditional on that
    single alternative, with no refitting or transfer evaluation.
    """
    rounds = len(decisions["Original"])
    for k in range(rounds):
        for name in ("CERT-RSI", "No-CSCV", "No-EValue", "Bonferroni", "Naive Holdout"):
            row = decisions[name][k]
            if row["choice"] is None:
                continue
            part = f"cert-{k}"
            check = policy.null_diagnostic(
                fetch(row["incumbent"], part),
                fetch(row["choice"], part),
                rounds,
                seed=seed,
                draws=draws,
            )
            return {
                "available": True,
                "round": k + 1,
                "source_policy": name,
                "incumbent": row["incumbent"],
                "choice": row["choice"],
                **check,
            }
    return {"available": False, "reason": "no paired certification scheduled"}
