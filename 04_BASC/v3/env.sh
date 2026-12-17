#!/usr/bin/env bash
set -euo pipefail
unset PYTHONOPTIMIZE
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
BASE="${BASE:-/root/autodl-tmp}"
export LAB="${BASC_HOME:-$BASE/v3_basc}"
export CUDA_VISIBLE_DEVICES='' MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUTF8=1 LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$LAB/mpl"
export PATH="$BASE/v2/env/ml/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/04_BASC:$BASE/v2/env/game-libs:$LAB/src/overcooked/src"
mkdir -p "$LAB"
