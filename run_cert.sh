#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env_cert.sh
branch=icml27_cert_rsi_fair
cd "$(git rev-parse --show-toplevel)"
guard() { [[ $(git branch --show-current) == "$branch" && ! -e "$CERT_HOME/stop" ]]; }
guard
exec 9>>"$CERT_HOME/queue.lock"
flock -n 9 || exit 0
echo $$ > "$CERT_HOME/queue.pid"
trap 'echo "$(date -Is) queue ended code=$?"' EXIT
engine() {
    guard
    if flock -n "$LAB/gpu.lock" true; then
        nohup setsid -f bash run_cert_gpu.sh 9>&- </dev/null >>"$CERT_HOME/logs/gpu.log" 2>&1
        sleep 3
    fi
}
run() {
    local attempt
    for attempt in 1 2 3; do
        guard
        engine
        echo "$(date -Is) $* attempt=$attempt"
        if "$@"; then return 0; fi
        sleep 20
    done
    return 1
}
publish() {
    local path="$1" attempt
    guard
    git add -- "$path"
    if ! git diff --cached --quiet -- "$path"; then
        git diff --cached --check -- "$path"
        git -c user.name=Codex -c user.email=codex@openai.com commit --only -m "results(cert): $path" -- "$path"
    fi
    for attempt in 1 2 3; do
        if timeout 90 git push origin HEAD:refs/heads/"$branch"; then return 0; fi
        sleep 8
    done
    echo "PUSH PENDING $path"
    echo "$path" >> "$CERT_HOME/logs/pending-push"
}
# Optional handoff from an already running, fit-only process.
if [[ ${1:-} == --after-fit && ${2:-} =~ ^[0-9]+$ ]]; then
    while grep -aq 'cert_rsi.search' "/proc/$2/cmdline" 2>/dev/null; do sleep 2; done
fi
suite() {
    local seed="$1" public="cert_rsi/results/seed$1" private="$CERT_HOME/runs/$1" name
    if [[ ! -s "$public/Base/metrics.json" || ! -s "$private/Base/metrics.json" ]]; then
        run python -c "from cert_rsi import base,measure,base_report; base.generate($seed); measure.score_base($seed); base_report.generate($seed)"
        publish "$public/Base"
    fi
    for name in AFlow MIPROv2 TextGrad ADAS DGM; do
        if [[ ! -e "$private/$name/frozen.json" ]]; then run python -m cert_rsi.search "$name" "$seed"; fi
        if [[ ! -e "$public/$name/metrics.json" || ! -e "$private/$name/audit-10.json" ]]; then run python -m cert_rsi.audit "$name" "$seed"; fi
        run python -m cert_rsi.report "$name" "$seed"
        publish "$public/$name"
    done
    run python -m cert_rsi.report all "$seed"
    publish "$public/phase1"
    run python -m cert_rsi.compare "$seed"
    publish "$public/phase2"
}
suite 17
if python -c 'from cert_rsi.infer import HOME, read; import sys; g=read(HOME/"runs/17/net_gain.json"); assert g["complete"] and g["seed"]==17; sys.exit(0 if g["passed"] else 10)'; then
    for seed in 42 123 2026; do suite "$seed"; done
    run python -m cert_rsi.extension
    publish cert_rsi/results/confirmatory
elif [[ $? != 10 ]]; then
    exit 1
else
    echo "Seed 17 did not unlock expansion."
fi
touch "$CERT_HOME/stop"
echo "queue complete"
