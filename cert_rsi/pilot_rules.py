"""MATH pilot replay. All proposal choices are frozen before certification.

Each controller has its own deployment history and 640-pair budget. A cache
hit across controllers still consumes a block and both logical token charges
on the controller using it. No choice consults another controller's results.
"""

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy.special import betaincinv

from . import policy, power_design as design, power_fit
from .replay import _Panels

PATHS = (
    "Original",
    "Naive Holdout",
    "Bonferroni",
    "Bonferroni192",
    "SignLOND192",
    "No-CSCV",
    "No-EValue",
    "CERT-RSI",
)
_BOOTSTRAP = {"Bonferroni192", "SignLOND192", "No-EValue", "CERT-RSI"}
_EMPIRICAL = {"Naive Holdout", "No-EValue"}
_PLANS = {plan.name: plan for plan in design.PLANS}
_TEST = {
    "Bonferroni": _PLANS["Bonf64-original"],
    "Bonferroni192": _PLANS["Bonf192"],
    "SignLOND192": _PLANS["SignLOND192"],
    "No-CSCV": _PLANS["eLOND192-stop"],
    "CERT-RSI": _PLANS["eLOND192-stop"],
}
_BLOCKS = design.POOL // design.BLOCK


@dataclass
class _State:
    incumbent: str
    rejected: set[str] = field(default_factory=set)
    used: int = 0
    tested: int = 0
    deployments: int = 0


def _entry(name, state, batch, fits):
    base = state.incumbent
    deltas = {i: x - fits[base] for i, x in fits.items()
              if i != base and i not in state.rejected}
    if name == "Original":
        choice = batch["selected"] if batch["selected"] != base else None
    elif name in _BOOTSTRAP:
        choice = power_fit.select_fit(deltas)
    else:
        positives = [i for i, x in deltas.items() if x.sum() > 0]
        choice = min(positives, key=lambda i: (-deltas[i].sum(), i), default=None)

    gain, score = 0.0, None
    if choice is not None:
        x = deltas[choice]
        gain = float(x.mean())
        if name in _BOOTSTRAP:
            score = float(power_fit.bootstrap_table(len(x))[(x > 0).sum(), (x < 0).sum()])
    return {
        "round": batch["round"], "incumbent": base,
        "choice": choice, "selected": base, "accepted": False,
        "fit_gain": gain, "bootstrap_score": score,
        "excluded_rejections": sorted(state.rejected.intersection(fits)),
        "cert_tokens": 0, "cert_blocks": [], "cert_count": 0,
        "alpha": None, "peak": None, "threshold": None, "first_crossing": None,
        "test_index": None, "looks": [], "reason": "no eligible fit edit",
    }


def _level(plan, state):
    if plan is None:
        return None
    family = Fraction(str(design.ALPHA))
    if plan.rule == "bonf":
        return family / design.ROUNDS
    weight = Fraction(design.WEIGHTS[state.tested], sum(design.WEIGHTS))
    return family * weight * (1 + state.deployments)


def _look(row, plan, wins, losses, added, peak, crossing):
    n = row["cert_count"]
    risk_ok = True
    if plan is not None and plan.risk:
        looks = 1 if plan.fixed else plan.blocks
        alpha = design.ALPHA / (design.ROUNDS * looks)
        upper = 1.0 if added == n else float(betaincinv(added + 1, n - added, 1 - alpha))
        risk_ok = added <= design.adverse_limit(n, looks)
        row.update(risk_ok=risk_ok, risk_upper=upper, risk_alpha=alpha)
    row.update(wins=wins, losses=losses, ties=n - wins - losses, risk_added=added)
    success = wins > losses
    if plan is not None:
        if plan.fixed:
            row["p"] = policy._sign_p(wins, losses)
            success = row["p"] <= row["alpha"]
        else:
            row.update(peak=float(peak), first_crossing=crossing)
            success = crossing is not None
    if wins <= losses:
        reason = "nonpositive certification gain"
    elif not success:
        reason = "sign test failed" if plan.fixed else "evidence below boundary"
    elif not risk_ok:
        reason = "risk noninferiority not established"
    else:
        reason = "accepted"
    row.update(reason=reason, accepted=reason == "accepted")
    keys = ("cert_count", "wins", "losses", "ties", "risk_added", "risk_upper",
            "risk_ok", "peak", "first_crossing", "p", "reason")
    row["looks"].append({k: row[k] for k in keys if k in row})


def _test(name, state, row, panels):
    plan = None if name in _EMPIRICAL else _TEST[name]
    fixed = plan is None or plan.fixed
    cap = 1 if plan is None else plan.blocks
    available = _BLOCKS - state.used
    if available < (cap if fixed else 1):
        row["reason"] = "insufficient fresh blocks"
        return
    level = _level(plan, state)
    boundary = None if fixed else 1 / level
    state.tested += 1
    row.update(
        test_index=state.tested,
        alpha=float(level) if level else None,
        threshold=float(boundary) if boundary else None,
    )
    peak, crossing = Fraction(1), None
    wins = losses = added = 0
    for b in range(1, min(cap, available) + 1):
        part = f"cert-{state.used}"
        left, right = policy._pair(
            panels.read(row["incumbent"], part), panels.read(row["choice"], part)
        )
        state.used += 1
        row["cert_blocks"].append(part)
        row["cert_tokens"] += int(left[2].sum() + right[2].sum())
        added += int((right[1] > left[1]).sum())
        delta = right[0] - left[0]
        if fixed:
            wins += int((delta > 0).sum())
            losses += int((delta < 0).sum())
        else:
            # Every paired prefix counts, including a crossing followed by losses.
            for j in np.flatnonzero(delta):
                wins += int(delta[j] > 0)
                losses += int(delta[j] < 0)
                peak = max(peak, Fraction(*design.evidence._ratio(wins, losses)))
                if crossing is None and peak >= boundary:
                    crossing = row["cert_count"] + int(j) + 1
        row["cert_count"] += design.BLOCK
        if fixed and b < cap:
            continue
        _look(row, plan, wins, losses, added, peak, crossing)
        if row["accepted"] or (not fixed and plan.futility and wins <= losses):
            break
    if not row["accepted"]:
        state.rejected.add(row["choice"])


def replay(archive, fetch):
    """Return decision records with no access to transfer data or model answers."""
    rounds = archive["rounds"]
    if len(rounds) != design.ROUNDS:
        raise ValueError("expected ten frozen fit rounds")

    def checked(ident, part):
        rows = fetch(ident, part)
        if len(rows) != design.BLOCK or any(r.get("task_id") is None for r in rows):
            raise ValueError("each panel requires 64 identified tasks")
        return rows

    panels = _Panels(archive, checked)
    paths = {name: [] for name in PATHS}
    states = {name: _State(rounds[0]["incumbent"]) for name in PATHS}
    for k, batch in enumerate(rounds, 1):
        base = batch["incumbent"]
        if batch["round"] != k or base != states["Original"].incumbent:
            raise ValueError("broken frozen search path")
        ids = {p["id"] for p in batch["candidates"] if p.get("valid", True)}
        if batch["selected"] not in ids | {base}:
            raise ValueError("invalid frozen choice")
        # The same batch is available to everyone, but each policy has its own
        # incumbent. Do not accidentally propose another policy's incumbent.
        scores = {
            i: policy._arrays(panels.read(i, "fit"))[0]
            for i in sorted(ids | {s.incumbent for s in states.values()})
        }
        choices = {
            name: _entry(name, state, batch, {i: scores[i] for i in ids | {state.incumbent}})
            for name, state in states.items()
        }
        for name, row in choices.items():
            state = states[name]
            if name == "Original":
                row.update(accepted=row["choice"] is not None, reason="frozen search")
            elif row["choice"] is not None:
                _test(name, state, row, panels)
            if row["accepted"]:
                state.incumbent = row["selected"] = row["choice"]
                state.deployments += 1
            row["blocks_remaining"] = _BLOCKS - state.used
            paths[name].append(row)
    if archive.get("final", states["Original"].incumbent) != states["Original"].incumbent:
        raise ValueError("frozen endpoint changed")
    return paths
