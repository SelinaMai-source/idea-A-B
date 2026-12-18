#!/usr/bin/env bash
# Attach to an existing v4 supervisor, retaining both of its queue locks.
set -eo pipefail
cd "$(dirname "$0")"
source env_v4.sh
log="$V4/logs/overlap"
if [[ ${1:-} == status ]]; then
    cat "$V4/logs/queue.status" "$log.status"
    tail -n 8 "$log.log" | cut -c1-180
    exit
fi
if [[ ${1:-} != --worker ]]; then
    if ! flock -n "$V4/overlap.lock" true; then echo 'Already active'; exit; fi
    nohup setsid -f bash "$PWD/run_overlap_v4.sh" --worker </dev/null >>"$log.log" 2>&1
    sleep 1
    cat "$log.status"
    exit
fi
exec 9>"$V4/overlap.lock"
flock -n 9 || exit 0
owner=$(sed -nE 's/.*pid=([0-9]+).*/\1/p' "$V4/logs/queue.status")
[[ $owner =~ ^[1-9][0-9]+$ ]]
identity=$(awk '{print $22}' /proc/"$owner"/stat)
parked=0
marker="$V4/logs/overlap.$$.parked"
state() {
    echo "$(date -u +%FT%TZ) pid=$$ owner=$owner $*" | tee "$log.status.tmp"
    mv "$log.status.tmp" "$log.status"
}
same_owner() {
    [[ -r /proc/$owner/stat && $(awk '{print $22}' /proc/"$owner"/stat) == "$identity" ]]
}
release_owner() {
    if ((parked)) && same_owner; then
        kill -CONT "$owner"
        parked=0
        rm -f -- "$marker"
    fi
}
trap 'code=$?; release_owner; state "stage=exit code=$code"' EXIT
trap 'exit 143' TERM INT
# A detached guard also releases the waiting shell if this launcher dies.
# Wait for the worker's inherited mutex before resuming the original queue.
parent_pid=$$
(
    exec 9>&-
    while [[ -r /proc/$parent_pid/stat ]] && [[ $(awk '{print $3}' /proc/"$parent_pid"/stat) != Z ]]; do sleep 5; done
    [[ -e $marker ]] || exit 0
    exec 9>"$V4/overlap.lock"
    flock 9
    if same_owner && [[ $(awk '{print $3}' /proc/"$owner"/stat) == T ]]; then
        kill -CONT "$owner"
    fi
    rm -f -- "$marker"
) </dev/null >>"$log.log" 2>&1 &
state "stage=waiting_for_preparation"
# Both initial cache jobs use these mutexes. Hold them for the life of this
# supervisor so that a later preparation cannot overlap a live model.
exec 5>"$V4/prepare-10.lock"
flock 5
exec 6>"$V4/prepare-05.lock"
flock 6
for cpu in 03 14; do
    [[ ! -e "$V4/runs/$cpu/published.json" ]] || continue
    state "stage=waiting_for_cpu cpu=$cpu"
    while same_owner && [[ ! -e "$V4/runs/$cpu/published.json" ]]; do
        if grep -q "pid=$owner stage=$cpu attempt=" "$V4/logs/queue.status" && python ops/v4_overlap.py probe "$owner" "$cpu"; then
            break
        fi
        sleep 12
    done
    same_owner || exit 0
    [[ ! -e "$V4/runs/$cpu/published.json" ]] || continue
    if [[ $cpu == 03 ]]; then stages=(05 10 11 12 13); else stages=(15 08); fi
    # Only park the waiting bash loop. Its foreground Python process and all
    # physical simulators keep running. No process group signal is used.
    same_owner || exit 0
    grep -q "pid=$owner stage=$cpu attempt=" "$V4/logs/queue.status" || continue
    printf '%s %s\n' "$owner" "$identity" >"$marker"
    parked=1
    kill -STOP "$owner"
    for gpu in "${stages[@]}"; do
        [[ ! -e "$V4/runs/$cpu/published.json" ]] || break
        [[ ! -e "$V4/runs/$gpu/published.json" ]] || continue
        for retry in 1 2 3; do
            state "stage=$gpu cpu=$cpu attempt=$retry"
            if CUDA_VISIBLE_DEVICES=0 python -u ops/v4_overlap.py worker "$owner" "$cpu" "$gpu"; then break; fi
            if ((retry==3)); then exit 1; fi
            sleep 45
        done
    done
    release_owner
    state "stage=returned_to_queue cpu=$cpu"
done
