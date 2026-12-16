"""Snapshot adaptation state. The official accuracy function still scores every batch.

Runs inside the upstream Python 3.9 environment. Only load private local run files.
"""

import inspect
import os
from pathlib import Path
import random
import sys
import time
import zipfile

import numpy as np
import torch


class BatchCheckpoint:
    def __init__(self, path, fingerprint, interval=25):
        if interval <= 0:
            raise ValueError("Invalid checkpoint interval")
        self.path = Path(path)
        self.fingerprint = fingerprint
        self.interval = interval
        self.outputs = []
        self.position = 0
        self.previous = None
        self.prior_seconds = 0.0
        self.started = time.monotonic()
        if self.path.is_file():
            with zipfile.ZipFile(self.path) as z:
                if z.testzip() is not None:
                    raise ValueError("Checkpoint CRC failure")
            options = {"map_location": "cpu"}
            if "weights_only" in inspect.signature(torch.load).parameters:
                options["weights_only"] = True
            state = torch.load(str(self.path), **options)
            if (
                state["fingerprint"] != fingerprint
                or state["cursor"] != len(state["outputs"])
                or not state["cursor"]
                or state["torch"] != str(torch.__version__)
            ):
                raise ValueError("Incompatible checkpoint")
            self.previous = state
            self.outputs = state.pop("outputs")
            self.prior_seconds = state["seconds"]
            print("checkpoint loaded", self.path.name, len(self.outputs), flush=True)

    def snapshot(self, model):
        if self.position != len(self.outputs):
            raise ValueError("Refusing a partial replay")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        optimizer = getattr(model, "optimizer", None)
        rng = np.random.get_state()
        state = dict(
            fingerprint=self.fingerprint,
            torch=str(torch.__version__),
            cursor=self.position,
            outputs=self.outputs,
            model=model.state_dict(),
            optimizer=optimizer.state_dict() if optimizer is not None else None,
            python=random.getstate(),
            numpy=(rng[0], rng[1].tolist(), *rng[2:]),
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None,
            seconds=self.prior_seconds + time.monotonic() - self.started,
        )
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(self.path)
        print("checkpoint saved", self.path.name, self.position, flush=True)

    def restore(self, model):
        # Load after returning the last archived prediction. Upstream can then
        # reset on the next corruption (Tent) or retain state (continual setup).
        state = self.previous
        model.load_state_dict(state["model"], strict=True)
        optimizer = getattr(model, "optimizer", None)
        if (optimizer is None) != (state["optimizer"] is None):
            raise ValueError("Optimizer mismatch")
        if optimizer is not None:
            optimizer.load_state_dict(state["optimizer"])
        random.setstate(state["python"])
        rng = state["numpy"]
        np.random.set_state((rng[0], np.asarray(rng[1], dtype=np.uint32), *rng[2:]))
        torch.set_rng_state(state["cpu"])
        if state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"])
        self.previous = None

    def wrap(self, accuracy):
        def score(model, *args, **kwargs):
            def forward(inputs):
                if self.position < len(self.outputs):
                    result = self.outputs[self.position].to(inputs.device)
                    if result.shape[0] != inputs.shape[0]:
                        raise ValueError("Changed evaluation batch size")
                    self.position += 1
                    if self.position == len(self.outputs):
                        self.restore(model)
                    return result
                result = model(inputs)
                self.outputs.append(result.detach().cpu().clone())
                self.position += 1
                if self.position % self.interval == 0:
                    self.snapshot(model)
                return result

            return accuracy(forward, *args, **kwargs)

        return score


def main():
    sys.path.insert(0, os.getcwd())
    import cifar10c as official

    path = Path(os.environ["CIFAR_CHECKPOINT"])
    checkpoint = BatchCheckpoint(path, os.environ["CIFAR_FINGERPRINT"])
    official.accuracy = checkpoint.wrap(official.accuracy)
    official.evaluate('"CIFAR-10-C evaluation.')
    if checkpoint.previous is not None or checkpoint.position != int(
        os.environ["CIFAR_BATCHES"]
    ):
        raise ValueError("Unexpected evaluation length")
    print("previous_seconds", checkpoint.prior_seconds, flush=True)


if __name__ == "__main__":
    main()
