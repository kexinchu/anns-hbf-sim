#!/usr/bin/env bash
set -euo pipefail
cd /dev/shm/hbf-merge-v10-20261204
bash build_gpu.sh >build_gpu_final.log 2>&1 &
task_build_pid=$!
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_86 --fmad=false -I/home/kec23008/hbf-official-topk-2026-11-20/faiss-src merge_bench.cu -o merge_bench >build_bench_final.log 2>&1
wait "$task_build_pid"
MERGE_IMPL=hybrid python3 guard.py ./merge_bench >merge_bench_final.log 2>&1
python3 select_merge_policy.py >merge_selection.log 2>&1
python3 guard.py ./native 0 baseline.jsonl >baseline.log 2>&1
python3 guard.py ./native 4 native_all.jsonl >native_all.log 2>&1
python3 gate.py >gate.log 2>&1
touch NATIVE_GATE_PASS
