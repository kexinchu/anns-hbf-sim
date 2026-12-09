#!/usr/bin/env bash
set -euo pipefail
cd /dev/shm/hbf-batch8-v11-20261204
test -f SMOKE_COMPLETE
python3 check_results.py smoke-b1 smoke-b8 >smoke-check.log 2>&1
python3 guard.py ./cosim_hbxim 8 80 144 0 4 primary >primary.log 2>&1
python3 check_results.py primary >primary-check.log 2>&1
mkdir -p b1-control
cd b1-control
for f in cosim_hbxim libbackend.so merge_policy.cfg queries.f32 gt.u32 guard.py; do ln -sf ../"$f" "$f"; done
python3 guard.py ./cosim_hbxim 1 80 88 0 0 k0 >k0.log 2>&1
python3 guard.py ./cosim_hbxim 1 80 88 4 4 k4 >k4.log 2>&1
cd ..
python3 check_results.py b1-control/k0 b1-control/k4 >b1-control-check.log 2>&1
touch RUN_COMPLETE
