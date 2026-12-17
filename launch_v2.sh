#!/usr/bin/env bash
# Redirect old launch shortcuts to the ordered queue. Never start the retired trainer.
exec "$(dirname "$0")/run_v2.sh" "$@"
