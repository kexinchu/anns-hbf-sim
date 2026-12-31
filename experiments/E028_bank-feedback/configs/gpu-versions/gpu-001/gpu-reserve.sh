#!/bin/bash
set -eo pipefail
source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec flock build/laion-ivf/scale/data/30m.gpu.lock .venv/bin/python -B experiments/E028_bank-feedback/code/gpu-run.py "$@"
