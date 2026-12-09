#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
SIM=/tmp/anns-cagra-closure-20261202
BUILD=$SIM/build
g++ -w -O2 -std=c++20 -I"$BUILD/eventlab-overlay/include" -I"$SIM/src" -I"$SIM/vendor/HBXim/src" -c cosim_hbxim.cpp -o cosim.o >build_adapter.log 2>&1
g++ cosim.o /dev/shm/hbf-batch8-v11-20261204/hbf_device.o "$BUILD/eventlab/libhbf_eventlab.a" "$BUILD/libanns_hbm.a" -L. -lbackend -Wl,-rpath,'$ORIGIN' -o cosim_hbxim
