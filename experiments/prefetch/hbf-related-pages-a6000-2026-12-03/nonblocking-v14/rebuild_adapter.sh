#!/usr/bin/env bash
set -euo pipefail
cd /dev/shm/hbf-nonblocking-v14-20261206
SIM=/tmp/anns-cagra-closure-20261202
BUILD=$SIM/build
g++ -w -O2 -std=c++20 -I"$BUILD/eventlab-overlay/include" -I"$SIM/src" -I"$SIM/vendor/HBXim/src" -c cosim_hbxim.cpp -o cosim.o >build_adapter.log 2>&1
g++ cosim.o /dev/shm/hbf-batch8-v11-20261204/hbf_device.o "$BUILD/eventlab/libhbf_eventlab.a" "$BUILD/libanns_hbm.a" -L. -lbackend -Wl,-rpath,'$ORIGIN' -o cosim_hbxim
python3 guard.py ./cosim_hbxim 1 80 81 0 2 smoke >smoke.log 2>&1
TEST_PREF_DELAY_PS=1000000000 python3 guard.py ./cosim_hbxim 1 80 81 2 2 stress-late >stress-late.log 2>&1
TEST_FRAMES=64 python3 guard.py ./cosim_hbxim 1 80 81 2 2 stress-frames >stress-frames.log 2>&1
OPENBLAS_NUM_THREADS=1 python3 audit_search.py smoke stress-late stress-frames >audit-smoke-stress.log 2>&1
touch ACCEPTED
