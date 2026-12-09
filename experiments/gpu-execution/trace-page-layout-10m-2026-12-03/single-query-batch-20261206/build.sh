#!/bin/sh
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SIM=${1:?simulator source directory required}
BUILD=${2:-$SIM/page-candidate-small/build}
${PYTHON:-python3} "$HERE/prepare_headers.py" "$BUILD/eventlab-overlay/include"
c++ -w -O2 -std=c++20 -I"$HERE/include" -I"$BUILD/eventlab-overlay/include" -I"$SIM/src" -I"$SIM/vendor/HBXim/src" "$HERE/replay.cpp" "$BUILD/eventlab/libhbf_eventlab.a" "$BUILD/libanns_hbm.a" -o "$HERE/replay"
c++ -O3 -std=c++17 -ffp-contract=off -shared -fPIC "$HERE/trace_engine.cpp" -o "$HERE/trace_engine.so"
