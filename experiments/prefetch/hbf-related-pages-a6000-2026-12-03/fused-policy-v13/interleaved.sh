#!/usr/bin/env bash
set -euo pipefail
cd /dev/shm/hbf-fused-policy-v13-20261206
SIM=/tmp/anns-cagra-closure-20261202
BUILD=$SIM/build
g++ -w -O2 -std=c++20 -I"$BUILD/eventlab-overlay/include" -I"$SIM/src" -I"$SIM/vendor/HBXim/src" -c cosim_interleaved.cpp -o interleaved.o >build_interleaved.log 2>&1
g++ interleaved.o /dev/shm/hbf-batch8-v11-20261204/hbf_device.o "$BUILD/eventlab/libhbf_eventlab.a" "$BUILD/libanns_hbm.a" -L. -lbackend -Wl,-rpath,'$ORIGIN' -o cosim_interleaved
python3 guard.py ./cosim_interleaved 8 144 176 0 0 paired-r0 >paired-r0.log 2>&1
python3 guard.py ./cosim_interleaved 8 144 176 0 1 paired-r1 >paired-r1.log 2>&1
touch PAIRED_COMPLETE
