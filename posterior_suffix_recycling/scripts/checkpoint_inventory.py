"""Inventory local artifacts without committing weights/datasets."""

from psr.utils import ROOT, sha256, json_write

rows = []
for path in sorted((ROOT / "checkpoints").rglob("*.pt")):
    rows.append(
        {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "reproduce": "BC smoke: psr bc --task <task> --family <family> --steps 2 --device cpu; runner: PSR_SMOKE_ATTEMPT=<fresh> python scripts/smoke_runner.py. Exact configuration is in corresponding results run folder.",
        }
    )
json_write(ROOT / "results/checkpoint_inventory.json", rows)
print(
    f'{len(rows)} local checkpoint files, {sum(r["bytes"] for r in rows)} bytes; no weights added to Git'
)
