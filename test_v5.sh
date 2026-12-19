#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env_v5.sh
[[ -z $CUDA_VISIBLE_DEVICES ]]
bash -n run_v5.sh
python -m unittest discover -s tests -p 'test_v5*.py' -v
