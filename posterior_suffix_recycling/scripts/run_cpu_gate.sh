#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg
if [ "$#" -eq 0 ]; then set -- all; fi
exec .venv/bin/python -m psr.cpu_gate.cli "$@"
