#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env_v3.sh
log=$V3/logs/queue
if [[ ${1:-} == status ]]; then
  if flock -n "$V3/queue.lock" true; then echo inactive; else echo active; fi
  cat "$log.status" || true
  tail -8 "$log.log"
  exit
fi
if [[ ${1:-} != --worker ]]; then
  if ! flock -n "$V3/queue.lock" true; then echo "Already active"; exit; fi
  nohup setsid -f bash "$PWD/run_v3.sh" --worker </dev/null >>"$log.log" 2>&1
  sleep 2
  if flock -n "$V3/queue.lock" true; then tail -20 "$log.log"; exit 1; fi
  cat "$log.status"
  exit
fi
exec 7>"$V3/queue.lock"
flock -n 7 || exit 0
exec 8>"$LAB/gpu.lock"
flock -n 8 || exit 1
state() {
 echo "$(date -u +%FT%TZ) pid=$$ $*" | tee "$log.status.tmp"
 mv "$log.status.tmp" "$log.status"
}
stage=setup
trap 'rc=$?; state stage=$stage exit=$rc' EXIT
for stage in 03 05 10 08 summary; do
  if [[ $stage != summary && -f "$V3/runs/$stage/published.json" ]]; then
    # The next stage independently validates all predecessor receipts.
    python -m suite3.execute "$stage" --verify-published
    continue
  fi
  for attempt in 1 2 3 4 5; do
    [[ "$(git branch --show-current)" == 12.12_v3 ]]
    git diff --quiet 56e04ca -- 04_BASC 06_WHI_MEM
    state "stage=$stage attempt=$attempt"
    if python -m suite3.execute "$stage" && python -m suite3.publish "$stage"; then
      break
    fi
    if ((attempt==5)); then exit 1; fi
    state "stage=$stage retry=$attempt"
    sleep "$((60*attempt))"
  done
done
stage=finished
