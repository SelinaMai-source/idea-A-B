import time
import json
import traceback
import numpy as np
from psr.envs.robomimic import RobotEnv
from psr.envs.chunk import execute_chunk
from psr.utils import ROOT, json_write

out = []
for task in ["can", "square"]:
    t = time.perf_counter()
    try:
        env = RobotEnv(
            task, normalize=(ROOT / "data" / task / "normalization.npz").exists()
        )
        obs = env.reset(20261128)
        states = []
        total = 0
        for _ in range(4):
            r = execute_chunk(env, np.zeros((4, 7)), 2)
            total += r.kappa
            states.append(
                {
                    "kappa": r.kappa,
                    "reward": r.reward,
                    "terminated": r.terminated,
                    "truncated": r.truncated,
                }
            )
        saved = env.state_dict()
        a = np.zeros(7)
        x = env.step(a)[0]
        env.load_state_dict(saved)
        y = env.step(a)[0]
        restore_error = float(np.max(np.abs(x - y)))
        assert restore_error < 1e-6, f"Resume observation mismatch: {restore_error}"
        out.append(
            {
                "task": task,
                "status": "PASSED",
                "obs_dim": len(obs),
                "action_dim": env.env.action_dimension,
                "primitive_steps": total + 2,
                "chunks": states,
                "restore_max_abs": restore_error,
                "normalization_available": env.normalization is not None,
                "wall_seconds": time.perf_counter() - t,
                "note": "Zero-action real MuJoCo viability check; not trained-policy performance.",
            }
        )
        env.close()
    except Exception as e:
        out.append(
            {
                "task": task,
                "status": "FAILED_ENV",
                "error": repr(e),
                "traceback": traceback.format_exc(),
                "wall_seconds": time.perf_counter() - t,
            }
        )
json_write(ROOT / "results/env_smoke.json", out)
print(json.dumps(out, indent=2))
