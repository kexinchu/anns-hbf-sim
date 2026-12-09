#!/usr/bin/env bash
set -euo pipefail
cd /dev/shm/hbf-simulator-v9-20261204
while [ ! -f COMPLETE ]; do
  if ! pgrep -f '^bash after_primary.sh$' >/dev/null; then
    echo 'Previous validation pipeline stopped without COMPLETE' >&2
    exit 1
  fi
  sleep 5
done
python3 guard.py /home/kec23008/miniconda3/bin/python check_gt.py >ground_truth_audit.log 2>&1
python3 collect_provenance.py >provenance.log 2>&1
touch ARCHIVE_READY
