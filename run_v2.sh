#!/usr/bin/env bash
# Run in a new session. File locks are inherited by training subprocesses.
set -eo pipefail
source /root/autodl-tmp/workdir/env_v2.sh
export PYTHONUTF8=1 LC_ALL=C.UTF-8
mkdir -p "$BASE/logs" "$LAB/runs"
log="$BASE/logs/priority"
if [[ ${1:-} == status ]]; then
  if flock -n "$LAB/series.lock" true; then echo inactive; else echo active; fi
  cat "$log.status" 2>/dev/null || true
  find "$LAB/runs" "$LAB/lcgp" -maxdepth 2 -name 'progress*.json' -printf '%T+ %p\n' | sort | tail -6 | while read -r stamp file; do echo "$stamp $(cat "$file")"; done
  tail -n 4 "$log.log" 2>/dev/null || true
  df -h "$LAB"
  exit
fi
if [[ ${1:-} != --worker ]]; then
  if ! flock -n "$LAB/series.lock" true; then echo "Already active"; exit; fi
  nohup setsid -f bash "$PWD/run_v2.sh" --worker </dev/null >>"$log.log" 2>&1
  sleep 1
  if flock -n "$LAB/series.lock" true; then tail -20 "$log.log"; exit 1; fi
  cat "$log.status"
  exit
fi
exec 7>"$LAB/series.lock"
flock -n 7 || exit 0
echo $$ >"$log.pid"
state() {
  echo "$(date -u +%FT%TZ) pid=$$ $*" | tee "$log.status.tmp"
  mv "$log.status.tmp" "$log.status"
}
stage=initializing
trap 'rc=$?; state stage=$stage exit=$rc' EXIT
[[ "$(git branch --show-current)" == 12.12_v2 ]]
git merge-base --is-ancestor e8ff701 HEAD
export PYTHONPATH="$PWD:$LAB/env/game-libs:$LAB/src/overcooked/src"
exec 8>"$LAB/gpu.lock"
flock 8
for stage in 10 03 05 06 08 summary; do
  task=(python -m realv2.screening "$stage")
  if [[ $stage == 03 ]]; then
    task=(env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m realv2.screening 03)
  fi
  if [[ $stage == 10 ]]; then task=(python -m 10_LC_NBA.run_exp); fi
  for attempt in 1 2 3 4 5; do
    state "stage=$stage attempt=$attempt"
    if "${task[@]}" && [[ "$(git rev-parse HEAD)" == "$(git ls-remote origin refs/heads/12.12_v2 | cut -f1)" ]]; then
      break
    else
      rc=$?
    fi
    if ((attempt==5 || rc==65)); then exit "$rc"; fi
    state "stage=$stage failure=$rc retry=$attempt"
    sleep "$((60*attempt))"
  done
done
stage=finished
# The old scratch retirement removed the parent .git of the frozen v3 worktree.
# Leave recovery data and both worktrees intact.
