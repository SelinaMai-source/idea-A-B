"""One isolated CUDA process per train or evaluation task."""

import sys
from pathlib import Path

import torch

from .core import read
from .protocol import directory


def main():
    action, path = sys.argv[1:]
    cfg = read(Path(path) / "config.json")
    if directory(cfg) != Path(path):
        raise ValueError("Unexpected job path")
    if action == "train":
        if cfg["method"] == "MaxMin-RLHF":
            from .maxmin import train_ppo

            train_ppo(cfg)
        else:
            from .align import train

            train(cfg)
    elif action == "evaluate":
        from .evaluate import evaluate

        evaluate(cfg)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    try:
        main()
    finally:
        torch.cuda.empty_cache()
