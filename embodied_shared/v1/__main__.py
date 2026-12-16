import argparse
import os
import sys
import subprocess
import time
from pathlib import Path
from .long import BASE, ROOT, TARGETS, save


def free():
    return int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ]
        )
    )


def worker(cmd, deps, name):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT)] + [str(BASE / "envs" / k) for k in deps]
    )
    before = free()
    if before < 16000:
        raise RuntimeError("GPU occupied")
    print("start", name, before, flush=True)
    rc = subprocess.call(cmd, env=env, cwd=ROOT)
    for attempt in range(10):
        after = free()
        if after >= before - 256:
            break
        time.sleep(1)
    else:
        raise RuntimeError("Check GPU memory release")
    if rc:
        raise subprocess.CalledProcessError(rc, cmd)
    save(
        ROOT / "reproduction" / f"gpu_{name}.json",
        dict(before_MiB=before, after_MiB=after),
    )


def resume():
    """Recover the long-running queue after a host restart. Never push from the CLI."""
    from . import cifar
    from .reports import audit
    from .plots import plot

    evidence = ROOT / "reproduction"
    if not all(
        (evidence / f"{part}_stella.json").is_file() for part in ("long", "gpu")
    ):
        worker(
            [sys.executable, "-m", "embodied_shared.v1.long", "stella"],
            ["long"],
            "stella",
        )
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(BASE / "envs/long")))
    )
    subprocess.run(
        [sys.executable, "-m", "embodied_shared.v1.version_check"],
        cwd=ROOT,
        env=env,
        check=True,
    )
    for method in cifar.TARGETS:
        if not all(
            (evidence / f"{part}_{method}.json").is_file() for part in ("cifar", "gpu")
        ):
            worker(
                [sys.executable, "-m", "embodied_shared.v1.cifar", method], [], method
            )
    audit(write=True)
    plot()
    audit()


def main():
    if Path.cwd() != ROOT or Path(os.environ["HOME"]) != BASE.parent:
        raise RuntimeError("Run through ./launch_embodied.sh v1")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["reproduce", "train", "evaluate", "audit"])
    parser.add_argument("--direction")
    parser.add_argument("--method")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--step", type=int)
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    if args.stage == "reproduce" and (ROOT / "historical_v1").is_dir():
        from .reports import audit
        audit()
        print("Historical run archived. Use launch_controlled.sh to continue the controlled queue.")
        return
    if args.stage == "reproduce":
        if args.method == "resume" and not args.direction:
            resume()
        elif args.direction == "02" and args.method == "video":
            worker([sys.executable, "-m", "embodied_shared.v1.video"], [], "video")
        elif args.method == "checks":
            worker(
                [sys.executable, "-m", "embodied_shared.v1.checks"],
                ["long", "cook"],
                "checks",
            )
        elif args.direction == "06" and (args.method is None or args.method in TARGETS):
            for method in [args.method] if args.method else TARGETS:
                worker(
                    [sys.executable, "-m", "embodied_shared.v1.long", method],
                    ["long"],
                    method,
                )
        elif args.direction == "09":
            from .cifar import TARGETS as vision

            if args.method and args.method not in vision:
                parser.error("Unknown CIFAR-10-C method")
            for method in [args.method] if args.method else vision:
                worker(
                    [sys.executable, "-m", "embodied_shared.v1.cifar", method],
                    [],
                    method,
                )
        elif args.direction == "04" and args.method == "lola":
            worker([sys.executable, "-m", "embodied_shared.v1.lola"], [], "lola")
        else:
            parser.error("See REPRODUCTION_REPORT.md for supported official runs")
    elif args.stage == "audit":
        from .reports import audit
        from controlled.report import audit as controlled_audit

        audit()
        controlled_audit()
    else:
        from .protocol import execute

        execute(args)


if __name__ == "__main__":
    main()
