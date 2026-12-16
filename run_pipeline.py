"""Sequential launcher with one experiment writer and one GPU process."""

import argparse, fcntl, os, sys, subprocess
from pathlib import Path
import yaml
from embodied_shared.data import ROOT

ORDER = [
    "09_DE_TTA",
    "01_RA_ACP",
    "04_BASC",
    "08_DR_CR",
    "05_A_DOS",
    "10_LC_NBA",
    "02_CS_BToM",
    "07_AW_EVOI",
    "03_NG_CVaR_SI",
    "06_WHI_MEM",
]


def gpu():
    return (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        .strip()
        .splitlines()[0]
    )


def launch():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=ORDER)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    if Path.cwd() != ROOT / "workdir" or Path(os.environ["HOME"]) != ROOT:
        raise RuntimeError("source embodied_env.sh")
    from embodied_shared.report import render, summary, audit

    with open(ROOT / "tmp/embodied.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in [args.only] if args.only else ORDER:
            folder = Path(name)
            cfg = yaml.safe_load((folder / "config.yaml").read_text())
            if args.verify:
                audit(folder)
                continue
            if not args.report_only:
                before = int(gpu())
                print(name, "free MiB", before, flush=True)
                if before < 16000:
                    raise RuntimeError("GPU occupied")
                subprocess.run(
                    [sys.executable, "-m", "embodied_shared.data", *cfg["kinds"]],
                    check=True,
                )
                subprocess.run(
                    [sys.executable, "-m", "embodied_shared.experiment", name],
                    check=True,
                )
                import torch, gc

                gc.collect()
                torch.cuda.empty_cache()
                after = int(gpu())
                if after < before - 1024:
                    raise RuntimeError("Check GPU memory release")
                from embodied_shared.core import atomic

                path = folder / "results/run_manifest.json"
                import json

                m = json.loads(path.read_text())
                m.setdefault("free_MiB", [before, after])
                atomic(path, m)
            render(folder)
            audit(folder)
        if all((Path(d) / "results/metrics.json").exists() for d in ORDER):
            summary(ORDER, check=args.verify)


if __name__ == "__main__":
    launch()
