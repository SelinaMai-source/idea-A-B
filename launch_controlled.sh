#!/usr/bin/env bash
# All active writers, including the historical finalizer, retain priority.
set -eo pipefail
script=$(realpath "$0")
source /root/autodl-tmp/workdir/embodied_env.sh
mkdir -p "$BASE/logs" "$BASE/tmp"
if [[ "${1:-}" != --worker ]]; then
  exec 5>>"$BASE/tmp/controlled.lock"
  if ! flock -n 5; then
    echo "Controlled queue is already registered."
    exit 0
  fi
  : > "$BASE/logs/controlled.pid"
  nohup setsid -f bash "$script" --worker </dev/null >>"$BASE/logs/controlled.log" 2>&1
  for attempt in {1..120}; do
    if [[ -s "$BASE/logs/controlled.pid" ]]; then
      echo "Registered $(cat "$BASE/logs/controlled.pid")  $BASE/logs/controlled.log"
      exit 0
    fi
    sleep .05
  done
  exit 1
fi
flock -n 5
status="$BASE/logs/controlled.status"
trap 'rc=$?; echo "exit $rc $(date -u +%FT%TZ) $(cat "$status")" > "$status"' EXIT
echo "$$" > "$BASE/logs/controlled.pid"
printf 'waiting for historical finalizer %s pid %s\n' "$(date -u +%FT%TZ)" "$$" | tee "$status"
exec 7>>"$BASE/tmp/v1-final.lock"
flock 7
exec 9>>"$BASE/tmp/v1-queue.lock"
flock 9
exec 8>>"$BASE/tmp/launch.lock"
flock 8
exec 6>>"$BASE/tmp/embodied.lock"
flock 6
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD:$BASE/v1/envs/tools:$BASE/v1/envs/cook:$BASE/v1/repos/overcooked_ai/src"
export CONTROLLED_ROOT="$PWD"
if [[ ! -f controlled/pipeline.py || ! -d historical_v1 ]]; then
  python "$(dirname "$script")/controlled/pipeline.py" --install
fi
python -m controlled.pipeline
