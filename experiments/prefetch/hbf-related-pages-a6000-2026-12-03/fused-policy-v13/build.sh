#!/usr/bin/env bash
set -euo pipefail
cd /dev/shm/hbf-fused-policy-v13-20261206
SIM=/tmp/anns-cagra-closure-20261202
BUILD=$SIM/build
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_86 --fmad=false -I/home/kec23008/hbf-official-topk-2026-11-20/faiss-src -Xcompiler -fPIC --shared backend.cu -o libbackend.so >build_gpu.log 2>&1 &
buildpid=$!
g++ -w -O2 -std=c++20 -I"$BUILD/eventlab-overlay/include" -I"$SIM/src" -I"$SIM/vendor/HBXim/src" -c cosim_hbxim.cpp -o cosim.o >build_adapter.log 2>&1
wait "$buildpid"
g++ cosim.o /dev/shm/hbf-batch8-v11-20261204/hbf_device.o "$BUILD/eventlab/libhbf_eventlab.a" "$BUILD/libanns_hbm.a" -L. -lbackend -Wl,-rpath,'$ORIGIN' -o cosim_hbxim
AUDIT_WAVES=smoke-waves.jsonl python3 guard.py ./cosim_hbxim 1 80 81 0 9 smoke >smoke.log 2>&1
touch SMOKE_COMPLETE
