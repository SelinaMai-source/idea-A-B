"""One-time migration. Preserve the original provenance and design reports byte for byte."""

from .report import *


def start():
    from embodied_shared.v1.reports import audit as original_audit

    root = ROOT / "historical_v1"
    for name in ["SUMMARY_REPORT.md", "NEXT_STEP_AUDIT.md"]:
        target = root / name
        target.parent.mkdir(exist_ok=True, parents=True)
        if not target.exists():
            shutil.copyfile(ROOT / name, target)
    for k in ORDER:
        folder, r, files = paths(k)
        original = [
            folder / "REPORT_v1.md",
            folder / "config_v1.json",
            *files,
            r / "optimization_log_v1.md",
        ]
        for f in original:
            target = root / f.relative_to(ROOT)
            target.parent.mkdir(exist_ok=True, parents=True)
            if not target.exists():
                shutil.copyfile(f, target)
        if not (folder / "REPORT_v0.md").is_file():
            shutil.copyfile(folder / "REPORT.md", folder / "REPORT_v0.md")
        if k in completed():
            continue
        m = module(k)
        spec = dict(
            direction=k,
            stage="controlled",
            seeds=list(SEEDS),
            method=m.NAME,
            baselines=m.BASELINES,
            ablations=m.ABLATIONS,
            metric=m.METRIC,
            budget=m.BUDGET,
            status="QUEUED",
        )
        save(folder / "config_v1.json", spec)
        save(files[0], dict(**spec, dev=None, test=None))
        save(files[1], dict(planned=m.ABLATIONS, observations=None))
        save(files[2], dict(status="QUEUED", observations=None))
        write(
            r / "optimization_log_v1.md",
            f"# {FOLDERS[k]} · 等待开发集评估\n\n" + m.BUDGET,
        )
        for name in ["REPORT.md", "REPORT_v1.md"]:
            write(
                folder / name,
                f"# {FOLDERS[k]} · 等待同骨干评测\n\n"
                + m.INFO
                + "\n\n"
                + m.BUDGET
                + "\n\n[原任务复现附录](../REPRODUCTION_REPORT.md) · [v0 结果](REPORT_v0.md)",
            )
    summary_files(True)
    original_audit()
    audit()


if __name__ == "__main__":
    start()
