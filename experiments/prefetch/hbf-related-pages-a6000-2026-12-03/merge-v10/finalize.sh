#!/usr/bin/env bash
set -euo pipefail
cd /dev/shm/hbf-merge-v10-20261204
while [ ! -f MATRIX_COMPLETE ]; do
  if ! pgrep -f '^bash run_matrix.sh$' >/dev/null; then
    echo 'Matrix stopped without completion marker' >&2
    exit 1
  fi
  sleep 5
done
python3 analyze.py >analysis.log 2>&1
python3 collect_provenance.py >provenance.log 2>&1
touch ARCHIVE_READY
