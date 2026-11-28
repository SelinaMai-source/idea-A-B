"""Four CPU processes by default; one policy/GPU worker in the parent."""

import multiprocessing as mp
import numpy as np
from psr.envs.robomimic import RobotEnv
from psr.envs.chunk import execute_chunk


def worker(pipe, task, seed):
    try:
        env = RobotEnv(task)
        obs = env.reset(seed)
        pipe.send(("ok", obs))
        while True:
            cmd, arg = pipe.recv()
            if cmd == "step":
                a, K, gamma, remaining = arg
                r = execute_chunk(env, a, K, gamma, remaining)
                next_obs = r.observation
                if r.terminated or r.truncated:
                    next_obs = env.reset()
                pipe.send(("ok", (r, next_obs)))
            elif cmd == "state":
                pipe.send(
                    ("ok", {"env": env.state_dict(), "rng": np.random.get_state()})
                )
            elif cmd == "restore":
                env.load_state_dict(arg["env"])
                np.random.set_state(arg["rng"])
                pipe.send(("ok", env.observation()))
            elif cmd == "close":
                env.close()
                break
    except BaseException:
        import traceback

        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


class Pool:
    def __init__(self, task, seed, n=4):
        ctx = mp.get_context("spawn")
        self.pipes = []
        self.processes = []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=worker, args=(b, task, seed * 1000 + i))
            p.start()
            b.close()
            self.pipes.append(a)
            self.processes.append(p)
        try:
            self.obs = np.stack([self.read(p) for p in self.pipes])
        except BaseException:
            self.close()
            raise

    def read(self, p):
        if not p.poll(120):
            raise TimeoutError("Robomimic worker did not respond in 120s")
        status, result = p.recv()
        if status != "ok":
            raise RuntimeError(result)
        return result

    def steps(self, actions, K, gamma, remaining):
        active = []
        for i, (p, a) in enumerate(zip(self.pipes, actions)):
            if remaining < 1:
                break
            count = min(K, remaining)
            p.send(("step", (a, K, gamma, count)))
            remaining -= count
            active.append(i)
        result = []
        for i in active:
            r, o = self.read(self.pipes[i])
            self.obs[i] = o
            result.append((i, r))
        return result

    def state_dict(self):
        for p in self.pipes:
            p.send(("state", None))
        return [self.read(p) for p in self.pipes]

    def load_state_dict(self, states):
        for p, s in zip(self.pipes, states):
            p.send(("restore", s))
        self.obs = np.stack([self.read(p) for p in self.pipes])

    def close(self):
        for p, proc in zip(self.pipes, self.processes):
            if proc.is_alive():
                try:
                    p.send(("close", None))
                except (BrokenPipeError, EOFError):
                    pass
            proc.join(timeout=5)
            p.close()
