#!/usr/bin/env bash
# Run from the repository root. Retry a contaminated GPU window after returning its VRAM.
set -eu
source experiments/laion-ivf-rabitq/scale256/strongdram/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while true; do
    rc=0
    taskset -c 4-7 .venv/bin/python -u experiments/laion-ivf-rabitq/scale256/delta30/online.py "$@" || rc=$?
    if [[ "$rc" != 75 ]]; then
        exit "$rc"
    fi
    sleep 2
done
