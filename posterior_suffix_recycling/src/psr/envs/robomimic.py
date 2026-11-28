import json
import os
import sys
import pickle
import numpy as np
from psr.utils import ROOT
from psr.data import KEYS


class RobotEnv:
    def __init__(self, task, normalize=True):
        # Lowdim tasks never render. Native MuJoCo's default macOS CGL import
        # assumes a legacy framework file absent on this Apple Silicon host.
        if sys.platform == "darwin":
            os.environ["MUJOCO_GL"] = "disable"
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
        self.last_observation = self.process(self.env.reset())
        return self.last_observation.copy()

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
        self.last_observation = self.process(obs)
        return self.last_observation.copy(), float(r), term, trunc, info

    def state_dict(self):
        import mujoco
        from psr.envs.state import capture_runtime

        sim = self.env.env.sim
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        integration = np.empty(mujoco.mj_stateSize(sim.model._model, spec))
        mujoco.mj_getState(sim.model._model, sim.data._data, integration, spec)
        return {
            "state": self.env.get_state(),
            "steps": self.steps,
            "integration": integration,
            "integration_spec": int(spec),
            "native_model": pickle.dumps(sim.model._model, protocol=5),
            "runtime": capture_runtime(self.env.env),
            "observation": self.last_observation.copy(),
        }

    def load_state_dict(self, s):
        import mujoco
        from psr.envs.state import restore_runtime

        self.env.reset_to(s["state"])
        sim = self.env.env.sim
        # XML round-trips truncate model constants. Keep the exact native MJB
        # serialization from this trusted local checkpoint for continuation.
        sim.model._model = pickle.loads(s["native_model"])
        sim.model.make_mappings()
        sim.data._data = mujoco.MjData(sim.model._model)
        mujoco.mj_setState(
            sim.model._model, sim.data._data, s["integration"], s["integration_spec"]
        )
        # Do not advance the solver / warm start by an extra mj_forward here.
        # Robosuite.step starts with its normal forward call; observations and
        # controller caches below are the exact saved decision-boundary values.
        restore_runtime(self.env.env, s["runtime"])
        self.steps = s["steps"]
        self.last_observation = s["observation"].copy()

    def observation(self):
        return self.last_observation.copy()

    def close(self):
        if hasattr(self.env, "close"):
            self.env.close()
