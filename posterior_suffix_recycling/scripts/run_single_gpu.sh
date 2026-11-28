#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${PSR_GPU_ID:-0}"
export OMP_NUM_THREADS=4
export MUJOCO_GL=egl
.venv/bin/psr hardware
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "BLOCKED_COMPUTE: CUDA required"'
.venv/bin/psr fetch-upstreams
.venv/bin/psr fetch-data
.venv/bin/python -m pytest -c pyproject.toml
.venv/bin/psr math
.venv/bin/psr parity
.venv/bin/psr smoke-env
for task in can square; do
  for family in flow diffusion; do
    if .venv/bin/python - "$task" "$family" <<'PY'
import json,sys,pathlib
p=pathlib.Path('results')/f'{sys.argv[1]}_{sys.argv[2]}_bc'/'status.json'
s=json.loads(p.read_text()) if p.exists() else {}
sys.exit(0 if s.get('status')=='COMPLETE_BC' else 1)
PY
    then continue; fi
    if [[ -f "checkpoints/$task/${family}_bc/latest.pt" ]]; then
      .venv/bin/psr bc --task "$task" --family "$family" --resume
    else
      .venv/bin/psr bc --task "$task" --family "$family"
    fi
  done
done
.venv/bin/psr pilot --resume
.venv/bin/psr summarize
# A measured pilot_decision.json and `psr freeze` are required before matrix.
if [[ -f configs/FROZEN.json ]]; then
  .venv/bin/psr matrix --resume
  .venv/bin/psr summarize
else
  echo 'Pilots finished. Record measured pilot_decision.json, freeze the main protocol, then: .venv/bin/psr matrix --resume'
fi
