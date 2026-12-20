#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env_v5.sh
log=$V5/logs/queue
if [[ ${1:-} == status ]]; then
    if flock -n "$V5/queue.lock" true; then echo inactive; else echo active; fi
    cat "$log.status" "$V4/logs/queue.status" 2>/dev/null || true
    for notice in "$V5"/review/*.md; do
        if [[ -f $notice ]]; then cat "$notice"; fi
    done
    tail -n 5 "$log.log" 2>/dev/null || true
    exit
fi
[[ $(git branch --show-current) == 12.12_v5 ]]
if [[ ${1:-} != --worker ]]; then
    if ! flock -n "$V5/queue.lock" true; then echo "v5 already active"; exit; fi
    nohup setsid -f bash "$PWD/run_v5.sh" --worker </dev/null >>"$log.log" 2>&1
    sleep 2
    if flock -n "$V5/queue.lock" true; then tail "$log.log"; exit 1; fi
    cat "$log.status"
    exit
fi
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
        if python -m suite5.relay "$stage" && CUDA_VISIBLE_DEVICES="$device" python -m suite5.publish "$stage"; then break; fi
        if ((attempt==5)); then exit 1; fi
        sleep "$((60*attempt))"
    done
    if [[ $resource == gpu ]]; then exec 8>&-; fi
done 9<<< "$plan"
stage=finished
