#!/usr/bin/env bash
# CPU-only validation on the experiment host. No benchmark outputs.
set -eo pipefail
source /root/autodl-tmp/workdir/env_v2.sh
cd "$BASE/workdir"
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD:$LAB/env/game-libs:$LAB/src/overcooked/src"
python tests/test_basc_hvp_sign.py -v
python -m unittest discover -v realv2/tests
python -m unittest -v realv2.panel.test_integration
