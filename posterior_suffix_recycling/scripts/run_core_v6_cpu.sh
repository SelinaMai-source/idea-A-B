#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND="${MPLBACKEND:-Agg}"
if [[ $# -eq 0 ]]; then set -- cpu; fi
exec "${PSR_PYTHON:-.venv/bin/python}" -m psr.core_v6.cli "$@"
