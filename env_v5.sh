# Isolated v5 outputs and an offline, CPU-only default.
v5_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$v5_dir"
export CUDA_VISIBLE_DEVICES="" BASE="$(dirname "$v5_dir")"
export LAB="$BASE/v2" HOME="$BASE" V3="$BASE/v3" V4="$BASE/v4" V5="$BASE/v5"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PYTHONUNBUFFERED=1 LC_ALL=C.UTF-8
export HF_HOME="$BASE/cache/hf" HF_DATASETS_CACHE="$LAB/hfcache" ALFWORLD_DATA="$LAB/data/alfworld"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true CUBLAS_WORKSPACE_CONFIG=:4096:8 GIT_TERMINAL_PROMPT=0
export XDG_CACHE_HOME="$V5/cache" XDG_CONFIG_HOME="$V5/config" XDG_DATA_HOME="$V5/share" TMPDIR="$V5/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR" MPLCONFIGDIR="$V5/cache/mpl" TORCH_HOME="$V5/cache/torch"
export TRITON_CACHE_DIR="$V5/cache/triton" CUDA_CACHE_PATH="$V5/cache/cuda" MPLBACKEND=Agg
export LC_SOURCE=helpsteer
mkdir -p "$V5"/{logs,runs,cache,tmp,config,share}
source "$LAB/env/ml/bin/activate"
export PYTHONPATH="$PWD:$V4/deps:$LAB/env/game-libs:$LAB/src/overcooked/src"
