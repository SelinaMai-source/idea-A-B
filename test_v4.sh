#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env_v4.sh
python -m unittest discover -s tests -p 'test_v4*.py' -v
python -m unittest -v 11_CERT_RSI.test_method 12_COEVOL_VERIF.test_method 13_META_EXP_RSI.test_method 14_REGIME_RSI.test_method 15_MICRO_SKILL_RSI.test_method
