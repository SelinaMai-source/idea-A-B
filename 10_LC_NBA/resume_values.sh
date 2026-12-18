#!/usr/bin/env bash
set -eo pipefail
cd /root/autodl-tmp/workdir
source env_v2.sh
export PYTHONUTF8=1 LC_ALL=C.UTF-8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
unset LC_SOURCE
log="$BASE/logs/values-queue"
if [[ ${1:-} != "--worker" ]]; then
  if ! flock -n "$LAB/lcgp/values-queue.lock" true; then echo "Already running"; exit; fi
  nohup setsid -f bash "$PWD/10_LC_NBA/resume_values.sh" --worker </dev/null >>"$log.log" 2>&1
  sleep 1
  cat "$log.status"
  exit
fi
exec 5>"$LAB/lcgp/values-queue.lock"
flock -n 5 || exit 0
state(){
  echo "$(date -u +%FT%TZ) pid=$$ $*" | tee "$log.status.partial"
  mv "$log.status.partial" "$log.status"
}
trap 'rc=$?; state "exit=$rc stage=$stage"' EXIT
stage=setup
[[ $(git branch --show-current) == 12.12_v2 ]]
for stage in select study continue; do
  case "$stage" in
    select) task=(bash 10_LC_NBA/select.sh) ;;
    study) task=(python -m 10_LC_NBA.run_exp) ;;
    continue) task=(python -m 10_LC_NBA.handoff resume) ;;
  esac
  for attempt in 1 2 3 4 5; do
    state "stage=$stage attempt=$attempt"
    if "${task[@]}"; then break; else rc=$?; fi
    if ((attempt==5)); then exit "$rc"; fi
    sleep "$((attempt*45))"
  done
done
stage=handed-off
