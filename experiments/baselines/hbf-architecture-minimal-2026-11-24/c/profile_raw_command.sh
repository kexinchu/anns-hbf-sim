#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/home/kec23008/hbf-architecture-minimal-2026-11-24
PROFILE_PREFIX=${1:?Pass a new absolute output prefix}
export CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 ANN_CUDA_PROFILE=1
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE
export LD_LIBRARY_PATH=/home/kec23008/miniconda3/envs/gpu-anns/lib
/usr/local/bin/nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o "${PROFILE_PREFIX}.trace" \
  /home/kec23008/miniconda3/envs/gpu-anns/bin/python "$TASK_ROOT/c/raw_bench.py" \
  --shared "$TASK_ROOT/a/shared/pq64" --rank "$TASK_ROOT/c/rank-direct1280.npy" \
  --nprobe 1280 --kernel sgemm --start 512 --count 128 --batch 128 \
  --repeats 1 --reserve-mib 384 --out "${PROFILE_PREFIX}.endpoint"
