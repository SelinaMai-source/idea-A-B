"""Run native MuJoCo dynamics in the isolated Safety-Gymnasium interpreter."""

import contextlib
import json
import sys

with contextlib.redirect_stdout(sys.stderr):
    import numpy as np
    import safety_gymnasium

    env = safety_gymnasium.make(sys.argv[1])
print(
    json.dumps(
        [
            list(env.observation_space.shape),
            env.action_space.low.tolist(),
            env.action_space.high.tolist(),
        ]
    ),
    flush=True,
)
for line in sys.stdin:
    cmd = json.loads(line)
    with contextlib.redirect_stdout(sys.stderr):
        if isinstance(cmd, int):
            x, _ = env.reset(seed=cmd)
            data = x.tolist()
        else:
            x, r, c, term, trunc, _ = env.step(
                np.asarray(cmd, dtype=env.action_space.dtype)
            )
            data = [x.tolist(), float(r), float(c), bool(term), bool(trunc)]
    print(json.dumps(data, allow_nan=False), flush=True)
env.close()
