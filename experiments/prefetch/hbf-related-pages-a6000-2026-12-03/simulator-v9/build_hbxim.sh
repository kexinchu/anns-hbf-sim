#!/bin/bash
set -eu
SIM=/tmp/anns-cagra-closure-20261202
BUILD=$SIM/build
g++ -w -O2 -std=c++20 -I"$BUILD/eventlab-overlay/include" -I"$SIM/src" -I"$SIM/vendor/HBXim/src" cosim_hbxim.cpp "$SIM/vendor/HBXim/src/physical/hbf/hbf_device.cpp" "$BUILD/eventlab/libhbf_eventlab.a" "$BUILD/libanns_hbm.a" -L. -lbackend -Wl,-rpath,'$ORIGIN' -o cosim_hbxim
