#!/usr/bin/env bash
# One experiment worker per machine. nohup / setsid detach stdin and the session.
set -eo pipefail
source /root/autodl-tmp/workdir/env_v2.sh
mkdir -p "$BASE/logs" "$LAB/runs/10"
log="$BASE/logs/v2-lc"
if [[ "${1:-}" == status ]]; then
  if [[ -s $log.pid ]] && kill -0 "$(cat "$log.pid")" 2>/dev/null && grep -aq 'launch_v2.sh' "/proc/$(cat "$log.pid")/cmdline"; then
    echo "active pid $(cat "$log.pid")"
  else
    echo "no active LC supervisor"
  fi
  cat "$log.status" 2>/dev/null || true
  python -m realv2.status
  tail -n 5 "$log.log" 2>/dev/null || true
  exit 0
fi
if [[ "${1:-}" != --worker ]]; then
  exec 9>"$LAB/lc.lock"
  if ! flock -n 9; then
    echo "LC worker already active. Use ./launch_v2.sh status"
    exit 0
  fi
  : > "$log.pid"
  nohup setsid -f bash "$PWD/launch_v2.sh" --worker </dev/null >>"$log.log" 2>&1
  for attempt in {1..100}; do
    if [[ -s "$log.pid" ]]; then echo "PID $(cat "$log.pid") log $log.log"; exit 0; fi
    sleep .1
  done
  echo "No worker PID. Inspect $log.log" >&2
  exit 1
fi
state() {
  echo "$(date -u +%FT%TZ) pid=$$ $*" | tee "$log.status.partial"
  mv "$log.status.partial" "$log.status"
}
trap 'rc=$?; state exit=$rc' EXIT
echo $$ > "$log.pid"
state waiting-for-gpu
exec 8>"$LAB/gpu.lock"
flock 8
state inputs
if [[ ! -s "$LAB/runs/10/pairs-train.json" || ! -s reports/v2/verified_sources.json ]]; then
  python -m realv2.fetch qwen
  python -m realv2.fetch pku
  python -m realv2.source_audit
fi
python -m realv2.cost
for split in train dev; do
  state reference-$split
  python -m realv2.pairs "$split"
done
if [[ ! -s "$LAB/runs/10/restart-verified.json" ]]; then
  state checking-checkpoint
  LC_RESUME_CHECK=1 python -m realv2.align smoke
  python -m realv2.align smoke
  python -m realv2.verify_restart
fi
state dev
python -m realv2.align dev
state experiments
python -m realv2.study
