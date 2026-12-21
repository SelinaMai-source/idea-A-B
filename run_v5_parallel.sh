#!/usr/bin/env bash
# The original supervisor owns test unlocks and all ordered publications.
set -eo pipefail
cd "$(dirname "$0")"
source env_v5.sh
logs=$V5/logs
case ${1:-} in
    status)
        bash run_v5.sh status
        if flock -n "$LAB/gpu.lock" true; then echo 'GPU lock free'; else echo 'GPU lock held'; fi
        nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
        nvidia-smi -i 0 --query-compute-apps=pid,used_gpu_memory --format=csv
        python - <<'PYTHON'
from suite5 import core

for stage in ("03", "11", "05", "10"):
    key = core.source_id(core.sources(stage))
    run = core.STORE / "runs" / stage / key
    if not run.exists() and stage != "05":
        continue
    counts = dict(dev=len(list(run.glob("dev-*.json"))), test=len(list(run.glob("test-*.json"))))
    if stage == "11":
        counts["dev_episodes"] = len(list(run.glob("dev/*/shared/episodes/*/*.json")))
    if stage == "05":
        pairs = "dev/*/shared/pairs/*/*/*.json"
        counts["prepared"] = len(list((core.STORE / "prep/05" / key).glob(pairs)))
        counts["installed"] = len(list(run.glob(pairs)))
    print(stage, key, counts)
PYTHON
        for name in watch overlap prepare05; do
            if [[ -f "$logs/$name.log" ]]; then tail -n 2 "$logs/$name.log" | cut -c1-180; fi
        done
        exit 0 ;;
    --watch) ;;
    '')
        bash run_v5.sh
        nohup setsid -f bash "$PWD/run_v5_parallel.sh" --watch </dev/null >>"$logs/watch.log" 2>&1
        exit 0 ;;
    *) echo 'usage: bash run_v5_parallel.sh [status]' >&2; exit 2 ;;
esac

exec 6>>"$V5/watch.lock"
flock -n 6 || exit 0
echo "$(date -u +%FT%TZ) watch pid=$$"
prepared=0
failures=0
while ! flock -n "$V5/queue.lock" true; do
    status=$(cat "$logs/queue.status" 2>/dev/null || true)
    if [[ -z "$status" || "$status" == *"stage=waiting_for_v4"* ]]; then
        sleep 5
        continue
    fi
    if [[ "$status" == *" exit="* || ! "$status" =~ stage=(03|11)[[:space:]] ]]; then break; fi
    if (( !prepared )); then
        nice -n 10 python -m ops.v5_prepare 6>&- >>"$logs/prepare05.log" 2>&1 &
        prepared=1
    fi
    # From stage 11 onwards, the primary supervisor automatically takes over
    # on the same lock, even if a development round is still finishing.
    if [[ "$status" == *"stage=11 "* ]]; then break; fi
    if ! flock -n "$LAB/gpu.lock" true; then
        sleep 5
        continue
    fi
    echo "$(date -u +%FT%TZ) checking 11 dev window"
    if python -m ops.v5_overlap 6>&- >>"$logs/overlap.log" 2>&1; then
        break
    else
        rc=$?
        if ((rc==75)); then sleep 5; continue; fi
        failures=$((failures+1))
        echo "$(date -u +%FT%TZ) dev worker failed rc=$rc attempt=$failures"
        if ((failures>=5)); then exit 1; fi
        sleep "$((15*failures))"
    fi
done
echo "$(date -u +%FT%TZ) leaving publication to the supervisor"
