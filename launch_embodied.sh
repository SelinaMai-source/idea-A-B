#!/usr/bin/env bash
set -eo pipefail
source /root/autodl-tmp/workdir/embodied_env.sh
prefix=pipeline
if [[ "${1:-}" == v1 || ( "${1:-}" == --worker && "${2:-}" == v1 ) ]]; then
  prefix=pipeline_v1
fi
if [[ "${1:-}" != --worker ]]; then
  exec 8>"$BASE/tmp/launch.lock"
  flock -n 8 || { echo 'An experiment worker already owns the lock.'; exit 1; }
  : >"$BASE/logs/$prefix.pid"
  nohup setsid -f bash "$PWD/launch_embodied.sh" --worker "$@" </dev/null >>"$BASE/logs/$prefix.log" 2>&1
  for attempt in {1..100}; do
    if [[ -s "$BASE/logs/$prefix.pid" ]]; then
      echo "Detached worker $(cat "$BASE/logs/$prefix.pid") · $BASE/logs/$prefix.log"
      exit 0
    fi
    sleep 0.05
  done
  echo "Worker did not report its PID. See $BASE/logs/$prefix.log" >&2
  exit 1
fi
shift
status="$BASE/logs/$prefix.status"
trap 'rc=$?; echo "exit $rc $(date -u +%FT%TZ)" > "$status"' EXIT
echo "running $(date -u +%FT%TZ)" > "$status"
echo "$$" >"$BASE/logs/$prefix.pid"
export PYTHONUNBUFFERED=1
printf '\n%s pid=%s %s\n' "$(date -u +%FT%TZ)" "$$" "$*"
if [[ "$prefix" == pipeline_v1 ]]; then
  shift
  export PYTHONPATH="$BASE/workdir:$BASE/v1/envs/tools:$BASE/v1/envs/cook:$BASE/v1/repos/overcooked_ai/src"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  flock -n "$BASE/tmp/embodied.lock" python -m embodied_shared.v1 "$@"
else
  python run_pipeline.py "$@"
fi
