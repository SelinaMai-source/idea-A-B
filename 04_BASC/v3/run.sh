#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
[[ "$(git branch --show-current)" == "12.12_v3" ]] || exit 2
if [[ "$1" != worker ]]; then
    nohup setsid -f nice -n 8 bash 04_BASC/v3/run.sh worker "$@" </dev/null >>"$LAB/run.log" 2>&1
    exit
fi
shift
exec 9>"$LAB/panel.lock"
flock -n 9 || exit 3
echo $$ >"$LAB/panel.pid"
trap 'echo "panel exit $? at $(date -u)"; rm -f "$LAB/panel.pid"' EXIT
date -u
python -u -m v3.runner "$@"
