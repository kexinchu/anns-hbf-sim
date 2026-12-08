#!/bin/bash
set -eu
NVCC=/usr/local/cuda/bin/nvcc
INC=/home/kec23008/hbf-official-topk-2026-11-20/faiss-src
$NVCC -O3 -std=c++17 -arch=sm_86 --fmad=false -I"$INC" -DNATIVE_MAIN backend.cu -o native
$NVCC -O3 -std=c++17 -arch=sm_86 --fmad=false -I"$INC" -Xcompiler -fPIC --shared backend.cu -o libbackend.so
