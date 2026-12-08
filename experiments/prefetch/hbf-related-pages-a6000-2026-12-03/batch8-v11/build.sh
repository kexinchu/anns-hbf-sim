#!/usr/bin/env bash
set -euo pipefail
cd /dev/shm/hbf-batch8-v11-20261204
rm -f SMOKE_COMPLETE RUN_COMPLETE
SIM=/tmp/anns-cagra-closure-20261202
BUILD=$SIM/build
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_86 --fmad=false -I/home/kec23008/hbf-official-topk-2026-11-20/faiss-src -Xcompiler -fPIC --shared backend.cu -o libbackend.so >build_gpu.log 2>&1 &
task_gpu_build_pid=$!
g++ -w -O2 -std=c++20 -I"$SIM/vendor/HBXim/src" -c "$SIM/vendor/HBXim/src/physical/hbf/hbf_device.cpp" -o hbf_device.o >build_device.log 2>&1
g++ -w -O2 -std=c++20 -I"$BUILD/eventlab-overlay/include" -I"$SIM/src" -I"$SIM/vendor/HBXim/src" -c cosim_hbxim.cpp -o cosim.o >build_adapter.log 2>&1
wait "$task_gpu_build_pid"
g++ cosim.o hbf_device.o "$BUILD/eventlab/libhbf_eventlab.a" "$BUILD/libanns_hbm.a" -L. -lbackend -Wl,-rpath,'$ORIGIN' -o cosim_hbxim
python3 guard.py ./cosim_hbxim 1 80 81 0 0 smoke-b1 >smoke-b1.log 2>&1
mv ledger-b1-q80-k0.jsonl smoke-ledger-b1.jsonl
python3 guard.py ./cosim_hbxim 8 80 88 0 0 smoke-b8 >smoke-b8.log 2>&1
mv ledger-b8-q80-k0.jsonl smoke-ledger-b8.jsonl
touch SMOKE_COMPLETE
