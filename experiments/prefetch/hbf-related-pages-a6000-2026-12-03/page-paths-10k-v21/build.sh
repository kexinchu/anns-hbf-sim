#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_86 --fmad=false -I/home/kec23008/hbf-official-topk-2026-11-20/faiss-src trace_main.cu -o trace_search >build.log 2>&1
