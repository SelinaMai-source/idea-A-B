import json
import os
import sys
import numpy as np
from psr.utils import ROOT
from psr.data import KEYS


class RobotEnv:
    def __init__(self, task, normalize=True):
        # Lowdim tasks never render. Native MuJoCo's default macOS CGL import
        # assumes a legacy framework file absent on this Apple Silicon host.
        if sys.platform == "darwin":
            os.environ.setdefault("MUJOCO_GL", "disable")
        import robomimic.utils.obs_utils as ObsUtils
        import robomimic.utils.env_utils as EnvUtils

        ObsUtils.initialize_obs_utils_with_obs_specs({"obs": {"low_dim": KEYS}})
        meta = json.loads((ROOT / "configs" / f"{task}_env.json").read_text())
        self.env = EnvUtils.create_env_from_metadata(
            env_meta=meta, render=False, render_offscreen=False, use_image_obs=False
        )
        self.limit = 300 if task == "can" else 400
        self.steps = 0
        self.normalization = None
        if normalize:
            self.normalization = dict(
                np.load(ROOT / "data" / task / "normalization.npz")
            )

    def process(self, obs):
        x = np.concatenate([obs[k] for k in KEYS]).astype("float32")
        assert x.shape == (23,)
        if self.normalization is not None:
            n = self.normalization
            x = 2 * ((x - n["obs_min"]) / (n["obs_max"] - n["obs_min"] + 1e-6) - 0.5)
        return x.astype("float32")

    def reset(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
        self.steps = 0
        return self.process(self.env.reset())

    def step(self, action):
        a = np.clip(np.asarray(action), -1, 1)
        if self.normalization is not None:
            n = self.normalization
            a = (a + 1) / 2 * (n["action_max"] - n["action_min"]) + n["action_min"]
        obs, r, done, info = self.env.step(a)
        self.steps += 1
        success = bool(self.env.is_success()["task"])
        info = dict(info, success=success)
        # Match upstream fixed horizon sparse reward; success does not force termination.
        term = bool(done)
        trunc = self.steps >= self.limit and not term
        return self.process(obs), float(r), term, trunc, info

    def state_dict(self):
        return {"state": self.env.get_state(), "steps": self.steps}

    def load_state_dict(self, s):
        self.env.reset_to(s["state"])
        self.steps = s["steps"]

    def observation(self):
        return self.process(self.env.get_observation())

    def close(self):
        if hasattr(self.env, "close"):
            self.env.close()
