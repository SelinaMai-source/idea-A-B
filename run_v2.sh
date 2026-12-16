#!/usr/bin/env bash
# Adopt an existing detached LC process. One supervisor, one GPU lease.
set -eo pipefail
source /root/autodl-tmp/workdir/env_v2.sh
mkdir -p "$BASE/logs" "$LAB/runs"
log="$BASE/logs/v2-series"
active() {
  [[ -s "$1.pid" ]] && kill -0 "$(cat "$1.pid")" 2>/dev/null &&
    grep -aq "$2" "/proc/$(cat "$1.pid")/cmdline"
}
if [[ ${1:-} == status ]]; then
  if active "$log" run_v2.sh; then echo "series active pid $(cat "$log.pid")"; else echo 'series inactive'; fi
  cat "$log.status" 2>/dev/null || :
  ./launch_v2.sh status
  for p in "$LAB"/runs/*/progress.json; do [[ ! -s "$p" ]] || { cat "$p"; echo; }; done
  df -h "$LAB" | tail -1
  exit
fi
if [[ ${1:-} != --worker ]]; then
  if ! flock -n "$LAB/series.lock" true; then echo "Already active"; exit; fi
  nohup setsid -f bash "$PWD/run_v2.sh" --worker </dev/null >>"$log.log" 2>&1
  for i in {1..50}; do
    if active "$log" run_v2.sh; then echo "series pid $(cat "$log.pid")"; exit; fi
    sleep .1
  done
  echo "Inspect $log.log" >&2; exit 1
fi
exec 7>"$LAB/series.lock"
flock -n 7 || exit 0
echo $$ >"$log.pid"
state() {
  echo "$(date -u +%FT%TZ) pid=$$ $*" | tee "$log.status.tmp"
  mv "$log.status.tmp" "$log.status"
}
stage=10
trap 'rc=$?; state stage=$stage exit=$rc' EXIT
[[ "$(git branch --show-current)" == 12.12_v2 ]]
git merge-base --is-ancestor f1b183e HEAD
lc="$BASE/logs/v2-lc"
for attempt in 1 2 3 4 5; do
  state "stage=10 attempt=$attempt waiting-for-LC"
  # Do not inherit the series lock into the detached trainer.
  if ! active "$lc" launch_v2.sh && ! grep -Eq 'exit=(0|3)$' "$lc.status" 2>/dev/null; then
    ./launch_v2.sh 7>&-
  fi
  flock "$LAB/lc.lock" true
  if grep -q 'exit=0$' "$lc.status" && [[ -s "$LAB/runs/10/test-results.json" ]]; then break; fi
  if grep -q 'exit=3$' "$lc.status" && [[ -s "$LAB/runs/10/development.json" ]] &&
      python -c 'from realv2.core import read,RUN;exit(read(RUN/"development.json")["passed"] is not False)'; then
    echo "10 negative dev, test remains locked"; break
  fi
  if ((attempt==5)); then exit 1; fi
  state "stage=10 abnormal exit, retry in $((60*attempt))s"
  sleep "$((60*attempt))"
done
export PYTHONPATH="$PWD:$LAB/env/game-libs:$LAB/src/overcooked/src"
exec 8>"$LAB/gpu.lock"
flock 8
for stage in 04 05 06 08 03; do
  for attempt in 1 2 3 4 5; do
    state "stage=$stage attempt=$attempt"
    if python -m realv2.panel.run "$stage"; then break; else rc=$?; fi
    if ((attempt==5 || rc==65)); then exit "$rc"; fi
    sleep "$((60*attempt))"
  done
done
stage=finished
