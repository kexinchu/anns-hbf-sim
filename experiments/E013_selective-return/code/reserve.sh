#!/usr/bin/env bash
set -eo pipefail
source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
export OMP_NUM_THREADS=1
exec flock build/laion-ivf/scale/data/30m.gpu.lock .venv/bin/python experiments/E013_selective-return/code/run.py "$@"
