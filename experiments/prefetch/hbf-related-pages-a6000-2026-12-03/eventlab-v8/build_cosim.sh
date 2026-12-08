#!/bin/bash
set -eu
SIM=/tmp/anns-cagra-closure-20261202
BUILD=$SIM/build
python3 prepare_headers.py "$BUILD/eventlab-overlay/include"
g++ -w -O2 -std=c++20 -Iinclude -I"$BUILD/eventlab-overlay/include" -I"$SIM/src" -I"$SIM/vendor/HBXim/src" cosim.cpp "$BUILD/eventlab/libhbf_eventlab.a" "$BUILD/libanns_hbm.a" -L. -lbackend -Wl,-rpath,'$ORIGIN' -o cosim
