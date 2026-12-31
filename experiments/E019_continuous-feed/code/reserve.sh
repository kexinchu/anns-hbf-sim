#!/bin/bash
set -eo pipefail
if [[ "$2" = gpu* ]]; then
  source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
  guard=(flock build/laion-ivf/scale/data/30m.gpu.lock)
else
  guard=(flock /tmp/anns-hbf-e019-cpu.lock nice -n 8)
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${guard[@]}" .venv/bin/python -B experiments/E019_continuous-feed/code/run.py "$@"
