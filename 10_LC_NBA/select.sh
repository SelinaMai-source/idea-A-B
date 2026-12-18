#!/usr/bin/env bash
# Single GPU. Wait for a separately launched feature job if one is active.
set -eo pipefail
source /root/autodl-tmp/workdir/env_v2.sh
export PYTHONUTF8=1 LC_ALL=C.UTF-8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec 6>"$LAB/lcgp/values.lock"
flock 6
[[ "$(git branch --show-current)" == 12.12_v2 ]]
if [[ -f "$LAB/lcgp/stakeholders/selected.json" ]] && grep -Fq '"overall": 0.67' "$LAB/lcgp/stakeholders/helpsteer/screen.json"; then
  cat "$LAB/lcgp/stakeholders/selected.json"
  exit 0
fi
LC_SOURCE=prism python -m 10_LC_NBA.screen
if [[ ! -f "$LAB/lcgp/stakeholders/selected.json" ]] || ! grep -Fq '"overall": 0.67' "$LAB/lcgp/stakeholders/helpsteer/screen.json"; then
  LC_SOURCE=helpsteer python -m 10_LC_NBA.screen
fi
cat "$LAB/lcgp/stakeholders/selected.json"
