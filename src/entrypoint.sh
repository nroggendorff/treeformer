#!/bin/bash
set -eo pipefail
echo "== $(date -u +%FT%TZ) $*" | tee -a log.txt
python3 -u -m "$1" "${@:2}" 2>&1 | tee -a log.txt
