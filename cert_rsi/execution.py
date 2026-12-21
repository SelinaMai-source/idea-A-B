"""Concurrent isolated workflow interpreters and one local batched model."""

import time
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Empty, Queue
from threading import Thread

from . import sandbox
from .bench import WORK as HOME
from .infer import ENGINE, digest, read, request, save
from .measure import BASE, CALLS, LIMIT, extract, score_output


class _PromptTooLong(ValueError):
    """Local workflow failure. No generation took place for this call."""


class Broker:
    def __init__(self, seed):
        self.seed = seed
        self.cache = HOME / "runs" / str(seed) / "prefix"
        self.pending = Queue()
        self.worker = Thread(target=self._serve, daemon=True)
        self.worker.start()

    def close(self):
        self.pending.put(None)
        self.worker.join()

    def llm(self, prompt):
        f = Future()
        self.pending.put((prompt, f))
        return f.result(timeout=1100)

    def _serve(self):
        while True:
            first = self.pending.get()
            if first is None:
                return
            queue = [first]
            cutoff = time.monotonic() + 0.35
            while len(queue) < 32:
                try:
                    queue.append(
                        self.pending.get(timeout=max(0, cutoff - time.monotonic()))
                    )
                except Empty:
                    break
            work = {}
            for prompt, f in queue:
                work.setdefault(prompt, []).append(f)
            try:
                paths = {p: self.cache / f"{digest(p)}.json" for p in work}
                new = sorted(p for p in work if not paths[p].exists())
                rejected = {}
                if new:
                    outputs = request(new, limit=LIMIT, seed=self.seed)
                    for p, v in zip(new, outputs, strict=True):
                        if v.get("workflow_status") == "workflow_error":
                            rejected[p] = v
                        else:
                            save(paths[p], v)
                for p, wait in work.items():
                    # A prefix supplied by an external prefetch may also be a rejection.
                    result = rejected[p] if p in rejected else read(paths[p])
                    if result.get("workflow_status") == "workflow_error":
                        for f in wait:
                            f.set_exception(_PromptTooLong("prompt too long"))
                        continue
                    for i, f in enumerate(wait):
                        f.set_result({**result, "cached": p not in new or i > 0})
            except Exception as exc:  # noqa: BLE001 - propagate the failure to every waiting caller
                for _, f in queue:
                    if not f.done():
                        f.set_exception(exc)


def _run(broker, program, task):
    calls = []
    errors = []

    def invoke(op, *args):
        if op == "test":
            return sandbox.run_tests(extract(args[0]), extract(args[1]))["passed"]
        if op != "llm" or len(args) != 1:
            raise ValueError("invalid request")
        try:
            out = broker.llm(args[0])
        except _PromptTooLong:
            # The sandbox terminates this workflow on callback failure. Keep
            # the costs of earlier successful calls, even on the failed task.
            raise
        except Exception as e:
            errors.append(str(e))
            raise
        calls.append(out)
        return out["text"]

    wf = sandbox.run_workflow(program["code"], task["prompt"], invoke, max_calls=CALLS)
    if errors:
        raise RuntimeError(errors)
    status = {"error": "workflow_error", "timeout": "timeout", "ok": "ok"}[wf["status"]]
    raw = dict(
        text=wf["answer"],
        workflow_status=status,
        calls=len(calls),
        truncated=any(x["truncated"] for x in calls),
        **{
            k: sum(x[k] for x in calls)
            for k in ("seconds", "input_tokens", "output_tokens")
        },
    )
    row = score_output(task, raw)
    return {
        **row,
        "cached_calls": sum(x["cached"] for x in calls),
        "workflow_seconds": wf["elapsed"],
    }


def evaluate(program, tasks, seed):
    """Resume at completed task batches. The cache key covers all hidden checks."""
    root = HOME / "runs" / str(seed) / "evaluations" / program["id"]
    key = digest([ENGINE, CALLS, LIMIT, seed, program["code"], tasks])
    final = root / f"{key}.json"
    if final.exists():
        rows = read(final)
        if [r["task_id"] for r in rows] != [t["id"] for t in tasks]:
            raise ValueError("cached task order")
        return rows
    rows = []
    broker = Broker(seed)
    try:
        with ThreadPoolExecutor(max_workers=32) as pool:
            for start in range(0, len(tasks), 32):
                shard = root / key / f"{start}.json"
                batch = tasks[start : start + 32]
                if not shard.exists():
                    partial = list(pool.map(lambda t: _run(broker, program, t), batch))
                    save(shard, partial)
                rows.extend(read(shard))
    finally:
        broker.close()
    assert [r["task_id"] for r in rows] == [t["id"] for t in tasks]
    save(final, rows)
    return rows


def fitted(program, tasks, seed):
    if program["id"] == BASE["id"]:
        return read(HOME / "runs" / str(seed) / "Base/fit.json")
    from .bench import ACTIVE

    if ACTIVE:
        scored = read(HOME / "runs" / str(seed) / "fit-scoring.json")
        if tasks != [{k: t[k] for k in ("id", "prompt")} for t in scored]:
            raise ValueError("wrong MATH fit shard")
        tasks = scored
    return evaluate(program, tasks, seed)
