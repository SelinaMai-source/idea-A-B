"""Native MuJoCo actuator parameters are reset on every physical episode."""

import json
import os
import subprocess

import numpy as np
import torch

from realv2.core import LAB
from suite3.risk import World

PROGRAM = """
import sys,json,contextlib
with contextlib.redirect_stdout(sys.stderr):
 import safety_gymnasium
 import numpy as np
 env=safety_gymnasium.make(sys.argv[1])
print(json.dumps([list(env.observation_space.shape),env.action_space.low.tolist(),env.action_space.high.tolist()]),flush=True)
initial=None
for line in sys.stdin:
 cmd=json.loads(line)
 with contextlib.redirect_stdout(sys.stderr):
  if isinstance(cmd,dict):
   x,_=env.reset(seed=cmd['seed'])
   model=env.unwrapped.task.model
   if initial is None:initial=model.actuator_gear.copy()
   model.actuator_gear[:]=initial*cmd['gain']
   assert np.any(model.actuator_gear)
   answer=x.tolist()
  else:
   x,r,c,d,t,_=env.step(np.asarray(cmd,dtype=env.action_space.dtype))
   answer=[x.tolist(),float(r),float(c),bool(d),bool(t)]
 print(json.dumps(answer,allow_nan=False),flush=True)
env.close()
"""


class Dynamics(World):
    def __init__(self):
        self.p = subprocess.Popen(
            [LAB / "env/safety/bin/python", "-u", "-c", PROGRAM, "SafetyPointGoal1-v0"],
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        shape, lo, hi = json.loads(self.p.stdout.readline())
        self.n = shape[0]
        self.m = len(lo)
        self.lo = np.asarray(lo)
        self.hi = np.asarray(hi)
        self.gain = 1.0

    def reset(self, seed):
        return torch.tensor(self.call({"seed": seed, "gain": self.gain}))
