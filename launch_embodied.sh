#!/usr/bin/env bash
set -eo pipefail
source /root/autodl-tmp/workdir/embodied_env.sh
if [[ "${1:-}" != --worker ]]; then
  exec 8>"$BASE/tmp/launch.lock"
  flock -n 8 || { echo 'An experiment worker already owns the lock.'; exit 1; }
  : >"$BASE/logs/pipeline.pid"
  nohup setsid -f bash "$PWD/launch_embodied.sh" --worker "$@" </dev/null >>"$BASE/logs/pipeline.log" 2>&1
  for attempt in {1..100}; do
    if [[ -s "$BASE/logs/pipeline.pid" ]]; then
      echo "Detached worker $(cat "$BASE/logs/pipeline.pid") · $BASE/logs/pipeline.log"
      exit 0
    fi
    sleep 0.05
  done
  echo "Worker did not report its PID. See $BASE/logs/pipeline.log" >&2
  exit 1
fi
shift
status="$BASE/logs/pipeline.status"
trap 'rc=$?; echo "exit $rc $(date -u +%FT%TZ)" > "$status"' EXIT
echo "running $(date -u +%FT%TZ)" > "$status"
echo "$$" >"$BASE/logs/pipeline.pid"
export PYTHONUNBUFFERED=1
printf '\n%s pid=%s %s\n' "$(date -u +%FT%TZ)" "$$" "$*"
python run_pipeline.py "$@"
