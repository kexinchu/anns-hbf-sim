#!/bin/bash
set -euo pipefail
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_86 --fmad=false -Xcompiler -fPIC -shared -I/home/kec23008/hbf-official-topk-2026-11-20/faiss-src backend.cu -o libbackend.so >build_gpu.log 2>&1
bash build.sh
