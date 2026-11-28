"""Explicit serializable Robosuite 1.4.1 runtime state.
The standard Robomimic demonstration state omits OSC goals, sensor scheduling,
null-space reference joints and MuJoCo solver warm starts. Those omissions matter
for exact training continuation. Functions / simulator pointers stay in the newly
constructed environment; only numerical runtime attributes are copied.
"""

import copy
import numbers
import numpy as np


def plain(value):
    if value is None or isinstance(
        value, (str, bytes, numbers.Number, np.ndarray, np.generic)
    ):
        return True
    if isinstance(value, (list, tuple)):
        return all(plain(x) for x in value)
    if isinstance(value, dict):
        return all(plain(k) and plain(v) for k, v in value.items())
    return False


def capture(obj):
    return {
        key: copy.deepcopy(value) for key, value in vars(obj).items() if plain(value)
    }


def restore(obj, state):
    for key, value in state.items():
        setattr(obj, key, copy.deepcopy(value))


def capture_runtime(env):
    robots = []
    for robot in env.robots:
        buffers = {
            key: capture(value)
            for key, value in vars(robot).items()
            if value.__class__.__module__.startswith("robosuite.utils.buffers")
        }
        robots.append(
            {
                "robot": capture(robot),
                "controller": capture(robot.controller),
                "gripper": capture(robot.gripper),
                "buffers": buffers,
            }
        )
    return {
        "env": capture(env),
        "robots": robots,
        "observables": {key: capture(value) for key, value in env._observables.items()},
    }


def restore_runtime(env, state):
    restore(env, state["env"])
    for robot, s in zip(env.robots, state["robots"]):
        restore(robot, s["robot"])
        restore(robot.controller, s["controller"])
        restore(robot.gripper, s["gripper"])
        for key, value in s["buffers"].items():
            restore(getattr(robot, key), value)
    for key, value in state["observables"].items():
        restore(env._observables[key], value)
