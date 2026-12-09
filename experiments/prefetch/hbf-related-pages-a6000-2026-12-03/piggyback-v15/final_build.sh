#!/usr/bin/env bash
set -euo pipefail
cd /dev/shm/hbf-piggyback-v15-20261206
bash build.sh
TEST_PREF_DELAY_PS=1000000000 python3 guard.py ./cosim_hbxim 1 80 81 3 3 stress-late >stress-late.log 2>&1
TEST_FRAMES=64 python3 guard.py ./cosim_hbxim 1 80 81 3 3 stress-frames >stress-frames.log 2>&1
python3 guard.py ./cosim_hbxim 8 80 88 2 3 smoke-b8 >smoke-b8.log 2>&1
OPENBLAS_NUM_THREADS=1 python3 audit_search.py smoke stress-late stress-frames smoke-b8 >audit-acceptance.log 2>&1
python3 audit_events.py smoke stress-late stress-frames smoke-b8 >events-acceptance.log 2>&1
touch ACCEPTED
python3 run.py >run.log 2>&1
