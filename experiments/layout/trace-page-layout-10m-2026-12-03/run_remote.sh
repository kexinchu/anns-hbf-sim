#!/usr/bin/env bash
set -euo pipefail
cd /home/kec23008/trace-page-layout-10m-2026-12-03
PY=/home/kec23008/miniconda3/envs/gpu-anns/bin/python
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
renice 10 -p $$ >/dev/null
exec 9>run.lock
flock -n 9 || { echo 'Another run is active'; exit 1; }
test ! -f final.json
g++ -O3 -std=c++17 -fPIC -shared -fopenmp -ffp-contract=off engine.cpp -o engine.so
"$PY" check_engine.py > correctness.log 2>&1
# Do not start GT on an occupied GPU. This is a preflight, not an exclusive reservation.
used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)
test "$used" -lt 256 || { echo 'GPU1 occupied; no GPU job launched'; exit 1; }
CUDA_VISIBLE_DEVICES=1 "$PY" prepare.py > prepare.log 2>&1
"$PY" runner.py > run.log 2>&1
