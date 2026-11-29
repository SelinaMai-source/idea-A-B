#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg
export PSR_FIXED_WORKERS=${PSR_FIXED_WORKERS:-3}
if [ "$#" -eq 0 ]; then set -- all; fi
exec .venv/bin/python -u -m psr.cpu_gate_v2.cli "$@"
