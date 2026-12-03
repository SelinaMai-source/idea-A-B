#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -eq 0 ]]; then set -- cpu; fi
exec "${PSR_PYTHON:-.venv/bin/python}" -m psr.core_v5.cli "$@"
