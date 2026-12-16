"""JSON-line bridge into the isolated official ALFWorld/TextWorld environment."""

import contextlib
import json
import sys

import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

env = None
for line in sys.stdin:
    command = json.loads(line)
    with contextlib.redirect_stdout(sys.stderr):
        if "game" in command:
            if env:
                env.close()
            env = textworld.start(
                command["game"],
                textworld.EnvInfos(
                    won=True, admissible_commands=True, extras=["gamefile"]
                ),
                wrappers=[AlfredDemangler(shuffle=False), AlfredInfos],
            )
            state = env.reset()
            done = False
        else:
            state, _, done = env.step(command["act"])
        result = {
            "obs": state.feedback,
            "legal": list(state.admissible_commands or []),
            "won": bool(state.won),
            "done": bool(done),
        }
    print(json.dumps(result), flush=True)
if env:
    env.close()
