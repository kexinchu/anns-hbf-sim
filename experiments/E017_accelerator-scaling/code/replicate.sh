#!/usr/bin/env bash
set -eo pipefail
if [[ $2 == profile || $2 == probe ]]; then
   source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
   reserve=(flock build/laion-ivf/scale/data/30m.gpu.lock)
else
   reserve=(nice -n 10)
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${reserve[@]}" .venv/bin/python -B experiments/E017_accelerator-scaling/code/replicate_run.py "$@"
