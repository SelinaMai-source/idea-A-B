source /root/autodl-tmp/workdir/embodied_env.sh
export LAB=$BASE/v2
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=90
export PYTHONUNBUFFERED=1 HF_DATASETS_CACHE=$LAB/hfcache ALFWORLD_DATA=$LAB/data/alfworld
export PYTHONPATH=$BASE/workdir:$BASE/v1/repos/overcooked_ai/src
export WANDB_DISABLED=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
test ! -f "$LAB/env/ml/bin/activate" || source "$LAB/env/ml/bin/activate"
