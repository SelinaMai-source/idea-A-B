#!/usr/bin/env bash
cd "$(dirname "${BASH_SOURCE[0]}")"
export CERT_HOME="$(dirname "$PWD")/cert_run"
export LAB="$(dirname "$PWD")/v2"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HOME="$(dirname "$PWD")/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$CERT_HOME/tmp/mpl" TMPDIR="$CERT_HOME/tmp" TRITON_CACHE_DIR="$CERT_HOME/tmp/triton"
umask 077
mkdir -p "$CERT_HOME"/{logs,data,tmp,runs,requests,responses}
source "$LAB/env/ml/bin/activate"
