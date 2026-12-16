"""Replayable movement trajectories in the author's Overcooked grid MDP."""

from .base import *

LAYOUTS = [
    "cramped_room",
    "asymmetric_advantages",
    "coordination_ring",
    "counter_circuit",
    "forced_coordination",
]


@lru_cache(None)
def trajectories():
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, Action

    data = {}
    for name in LAYOUTS:
        mdp = OvercookedGridworld.from_layout_name(name)
        g = np.random.default_rng(keyed(name))
        traces = []
        for j in range(24):
            s = mdp.get_standard_start_state()
            trace = []
            for t in range(32):
                a = tuple(Action.ALL_ACTIONS[i] for i in g.integers(5, size=2))
                pos = np.array(s.player_positions)
                s, _ = mdp.get_state_transition(s, a)
                moved = np.abs(np.array(s.player_positions) - pos).sum(1)
                blocked = (np.abs(np.array(a)).sum(1) > 0) & (moved == 0)
                trace.append([*moved, *blocked])
            traces.append(trace)
        data[name] = np.array(traces, float)
    return data
