"""Read-only progress for the LC job, including the latest durable step."""

from .core import RUN, read


def status():
    for phase in ("dev", "test"):
        jobs = sorted(
            (RUN / phase).glob("*/config.json"), key=lambda p: p.stat().st_mtime
        )
        if not jobs:
            continue
        trained = sum((p.parent / "trained.json").is_file() for p in jobs)
        measured = sum((p.parent / "metrics.json").is_file() for p in jobs)
        print(
            f"{phase}   jobs started {len(jobs)}   trained {trained}   evaluated {measured}"
        )
        for cfg in jobs:
            path = cfg.parent
            if (path / "metrics.json").exists():
                continue
            saved = sorted(
                path.glob("checkpoint-*/complete.json"),
                key=lambda p: int(p.parent.name.split("-")[-1]),
            )
            step = ""
            if saved:
                training = read(saved[-1].parent / "trainer_state.json")
                step = f"checkpoint {training['global_step']}/{training['max_steps']}"
            stage = "evaluation" if (path / "trained.json").exists() else "training"
            print(path.name, stage, step)
    print("test plan frozen" if (RUN / "freeze.json").exists() else "test locked")
    if (RUN / "current.json").exists():
        print("queue", read(RUN / "current.json")["stage"])


if __name__ == "__main__":
    status()
