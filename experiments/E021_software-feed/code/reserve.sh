#!/bin/bash
set -eo pipefail
if [[ $2 == gpu* || $2 == profile ]]; then
    source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
    lock=(flock build/laion-ivf/scale/data/30m.gpu.lock)
else
    lock=(flock /tmp/anns-hbf-e021-cpu.lock nice -n 8)
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${lock[@]}" .venv/bin/python -B experiments/E021_software-feed/code/run.py "$@"
