#!/usr/bin/env bash
# Keep the registered experiment files immutable. Only the supervisor publishes.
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
    --watch|--worker) ;;
    '')
        [[ $(git branch --show-current) == 12.12_v5 ]]
        if flock -n "$V5/queue.lock" true; then
            nohup setsid -f bash "$PWD/run_v5_parallel.sh" --worker </dev/null >>"$logs/queue.log" 2>&1
            sleep 2
            if flock -n "$V5/queue.lock" true; then tail "$logs/queue.log"; exit 1; fi
        fi
        cat "$logs/queue.status"
        nohup setsid -f bash "$PWD/run_v5_parallel.sh" --watch </dev/null >>"$logs/watch.log" 2>&1
        exit 0 ;;
    *) echo 'usage: bash run_v5_parallel.sh [status]' >&2; exit 2 ;;
esac

# Use the original lock, handoff, stage order and retries. Keep the active
# worker function in memory so edits to status display cannot affect it.
run_queue() {
    log=$V5/logs/queue
    exec 7>>"$V5/queue.lock"
    flock -n 7 || exit 0
    state() {
        echo "$(date -u +%FT%TZ) pid=$$ $*" | tee "$log.status.tmp"
        mv "$log.status.tmp" "$log.status"
    }
    stage=waiting_for_v4
    trap 'rc=$?; state "stage=$stage exit=$rc"' EXIT
    plan=$(python -m suite5.relay plan)
    [[ -n $plan ]]
    echo "v5 schedule"
    echo "$plan"
    state "stage=$stage device=cpu"
    python -m suite5.relay wait
    export V5_SUPERVISOR=$$
    while read -r -u 9 stage resource; do
        device=''
        if [[ $resource == gpu ]]; then
            state "stage=$stage waiting_for_gpu_lock"
            exec 8>>"$LAB/gpu.lock"
            flock 8
            device=0
        elif [[ $resource != cpu ]]; then
            exit 1
        fi
        for attempt in 1 2 3 4 5; do
            state "stage=$stage device=$resource attempt=$attempt"
            if python -m suite5.relay "$stage" && CUDA_VISIBLE_DEVICES="$device" python -m ops.v5_rev0 "$stage"; then break; fi
            if ((attempt==5)); then exit 1; fi
            sleep "$((60*attempt))"
        done
        if [[ $resource == gpu ]]; then exec 8>&-; fi
    done 9<<< "$plan"
    stage=finished
}
if [[ $1 == --worker ]]; then
    run_queue
    exit 0
fi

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
