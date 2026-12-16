#!/usr/bin/env bash
# Pure Python utilities and binary wheels visible only in the downstream workers.
set -eo pipefail
source /root/autodl-tmp/workdir/env_v2.sh
python -m pip install --target "$LAB/env/game-libs" --no-deps \
  gymnasium==1.1.1 pygame==2.6.1 opencv-python-headless==4.11.0.86 \
  rank-bm25==0.2.2 ijson==3.4.0 cloudpickle==3.1.1 farama-notifications==0.0.4
