#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env_v4.sh
log=$V4/logs/queue
if [[ ${1:-} == status ]]; then
 if flock -n "$V4/queue.lock" true; then echo inactive; else echo active; fi
 cat "$log.status" "$V3/logs/queue.status" 2>/dev/null || true
 tail -6 "$log.log" 2>/dev/null || true
 exit
fi
if [[ ${1:-} != --worker ]]; then
 if ! flock -n "$V4/queue.lock" true; then echo 'Already active'; exit; fi
 nohup setsid -f bash "$PWD/run_v4.sh" --worker </dev/null >>"$log.log" 2>&1
 sleep 2
 if flock -n "$V4/queue.lock" true; then tail "$log.log"; exit 1; fi
 cat "$log.status"
 exit
fi
exec 7>"$V4/queue.lock"
flock -n 7 || exit 0
state() {
 echo "$(date -u +%FT%TZ) pid=$$ $*" | tee "$log.status.tmp"
 mv "$log.status.tmp" "$log.status"
}
stage=waiting_for_v3
trap 'rc=$?; state stage=$stage exit=$rc' EXIT
state "stage=$stage device=cpu"
for retry in 1 2 3 4 5; do
 if python -m suite4.handoff; then break; fi
 if ((retry==5)); then exit 1; fi
 sleep 90
done
exec 8>"$LAB/gpu.lock"
flock 8
export RSI_ENGINE=$$
for stage in 03 05 10 08 11 12 13 14 15 summary; do
 for retry in 1 2 3 4 5; do
  state "stage=$stage attempt=$retry"
  if CUDA_VISIBLE_DEVICES=0 python -m suite4.publish "$stage"; then break; fi
  if ((retry==5)); then exit 1; fi
  sleep "$((60*retry))"
 done
done
stage=finished
