#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env_cert.sh
[[ $(git branch --show-current) == icml27_cert_rsi_fair ]]
exec 8>>"$LAB/gpu.lock"
flock -n 8 || exit 0
for attempt in 1 2 3; do
    [[ ! -f "$CERT_HOME/stop" ]] || exit 0
    if (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) >= 21900 )); then
        if CUDA_VISIBLE_DEVICES=0 python -m cert_rsi.infer; then exit 0; fi
    fi
    sleep 10
done
exit 1
