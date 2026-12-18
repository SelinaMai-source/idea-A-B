"""Training-only proposal logs and replayable official task rollouts."""

import gc
from contextlib import contextmanager

import numpy as np
import torch

from realv2.core import qwen, read, tokenizer, write
from realv2.panel.common import seed_all
from suite3 import reflect as actor
from suite3 import stop

from .core import digest, result


class Agent:
    def __init__(self, j):
        self.j = j
        seed_all(j.seed)
        self.tok = tokenizer()
        self.net = qwen().eval()
        self.bridge = actor.old.Bridge()

    def episode(self, game, memory="", variant=0, logging=False, trial=0):
        key = digest(str((str(game), memory, variant, logging, trial)))
        return actor.play(
            self.bridge,
            self.net,
            self.tok,
            game,
            memory,
            self.j.rng("play", key),
            self.j.common / "episodes" / key[:2] / (key + ".json"),
            logging,
            variant,
        )

    def describe(self, prompt, label, limit=48):
        key = digest(str((prompt, label, limit)))
        f = self.j.common / "generation" / (key + ".json")
        return self.j.cached(
            f,
            lambda: actor.old.text(
                self.net, self.tok, prompt, self.j.rng(label), limit
            ),
        )

    def choose(self, prompt, options):
        text, _, _ = actor.choose(self.net, self.tok, prompt, options)
        return options.index(text)

    def tokens(self, s):
        return len(self.tok.encode(s, add_special_tokens=False))


@contextmanager
def agent(job):
    a = Agent(job)
    try:
        yield a
    finally:
        a.bridge.close()
        del a.net
        gc.collect()
        torch.cuda.empty_cache()


# Exclude two task families from evolution as well as validation.
TRANSFER_FAMILIES = {"pick_heat_then_place_in_recep", "look_at_obj_in_light"}


def family(game):
    return game.parent.parent.name.split("-")[0]


def evolution(split):
    if split not in ("train", "valid_train"):
        raise ValueError("invalid evolution split")
    return [g for g in actor.old.games(split) if family(g) not in TRANSFER_FAMILIES]


def transfer_report(games, values, key, stride=1):
    held = [i for i, g in enumerate(games) if family(g) in TRANSFER_FAMILIES]
    if len(held) == 0:
        raise ValueError("missing reserved family")
    return {
        "families": sorted(TRANSFER_FAMILIES),
        "n": len(held),
        "metric": key,
        "means": {
            name: float(np.mean([rows[stride * i][key] for i in held]))
            for name, rows in values.items()
        },
    }


def tasks(j):
    if j.split == "test":
        return actor.old.games("valid_unseen")
    # Keep the extra transfer families unavailable even to development.
    return [
        g for g in actor.old.games("valid_seen") if family(g) not in TRANSFER_FAMILIES
    ][:12]


def risk(e):
    actions = [r["action"] for r in e["steps"]]
    return float(1 - len(set(actions)) / max(1, len(actions)))


def paired_rows(names, metrics, values, ids, active, details, constraints=None):
    if not ids or len(set(ids)) < 2:
        raise ValueError("insufficient evaluation clusters")
    units = {k: {"ids": ids} for k in metrics}
    scores = {}
    for m in names:
        scores[m] = {}
        for k in metrics:
            series = [float(r[k]) for r in values[m]]
            if len(series) != len(ids):
                raise ValueError("incomplete tasks")
            scores[m][k] = float(np.mean(series))
            units[k][m] = series
    return result(scores, active, details, constraints=constraints, units=units)


def kitchen(j, layout, partner=0):
    from suite3.stop import cook

    kit = cook.Kitchen(cook.OvercookedGridworld.from_layout_name(layout))
    model = stop.clone_train(j.run, j.rng("partner", partner), kit.mdp, layout)
    return kit, cook.fast_policy(model)


def kitchen_policy(j, layout, seed, variant):
    from suite3.stop import cook

    path = j.common / "planner" / layout / f"{seed}-{variant}.json"
    if path.exists():
        return read(path)
    kit, policy = kitchen(j, layout)
    env = cook.OvercookedEnv.from_mdp(kit.mdp, horizon=400, info_level=0)
    rng = np.random.default_rng(seed)
    draw = rng.random((400, 2))
    blocked = 0
    for t in range(400):
        state = env.state
        before = tuple(p.position for p in state.players)
        own = cook.sample(policy(cook.human_input(kit, state, 0)), draw[t, 0])
        other = cook.sample(policy(cook.human_input(kit, state, 1)), draw[t, 1])
        if (
            variant == 1
            or (variant == 2 and blocked > 1)
            or (variant == 3 and t % 4 == 0)
        ):
            own = kit.teacher(state, kit.describe(state, 0), rng)
        env.step((cook.Action.ALL_ACTIONS[own], cook.Action.ALL_ACTIONS[other]))
        if tuple(p.position for p in env.state.players) == before:
            blocked += 1
        else:
            blocked = 0
    deliveries = sum(len(v) for v in env.game_stats["soup_delivery"])
    human = sum(
        len(env.game_stats[k][1])
        for k in ("potting_onion", "potting_tomato", "dish_pickup")
    )
    out = {
        "success": float(deliveries > 0),
        "risk": float(human == 0),
        "soups": deliveries,
    }
    write(path, out)
    return out
