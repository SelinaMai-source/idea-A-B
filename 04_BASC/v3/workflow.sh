#!/usr/bin/env bash
# Run or resume a development round. One lock also protects standalone phases.
source "$(dirname "$0")/env.sh"
[[ "$(git branch --show-current)" == 12.12_v3 ]]
r=${1:-0}
[[ "$r" =~ ^[012]$ ]]
if [[ ${2:-} != --worker ]]; then
    nohup setsid -f nice -n 8 bash 04_BASC/v3/workflow.sh "$r" --worker </dev/null >>"$LAB/workflow.log" 2>&1
    exit
fi
exec 9>"$LAB/panel.lock"
flock 9
echo $$ >"$LAB/panel.pid"
trap 'echo "workflow exit $? at $(date -u)"; rm -f "$LAB/panel.pid"' EXIT
date -u
export WORKERS=${WORKERS:-14}
export PYTHONUNBUFFERED=1
if [[ ! -e 04_BASC/results/freeze_v3.json ]]; then
    if [[ $r == 0 ]]; then
        python -m v3.runner stage1
        python -m v3.analysis
    else
        python -c 'import sys; from v3.gate import evidence; assert all(not evidence(i)["screen"]["passed"] for i in range(int(sys.argv[1])))' "$r"
    fi
    date -u
    python -m v3.runner stage2 "$r"
    python -m v3.gate dev "$r"
fi
if [[ -e 04_BASC/results/freeze_v3.json ]]; then
    python -m v3.runner test "$r"
    python -m v3.gate test "$r"
fi
