#!/bin/bash
set -euo pipefail
test "$(hostname -s)" = cloudsys01
task_site=/dev/shm/hbf-nav-budget2g-kec23008-20261203/cuvs2610/lib/python3.13/site-packages
task_dir=/home/kec23008/hbf-nav-budget2g-2026-12-03/native-bridge
g++ -std=c++20 -O2 -DRAFT_SYSTEM_LITTLE_ENDIAN=1 "$task_dir/offline_builder.cpp" \
 -I"$task_site/libraft/include/rapids" -I"$task_site/libcuvs/include" \
 -I"$task_site/libraft/include" -I"$task_site/librmm/include" \
 -I"$task_site/rapids_logger/include" -I"$task_site/libkvikio/include" -I/usr/local/cuda/include \
 -L"$task_site/libcuvs/lib64" -L"$task_site/librmm/lib64" \
 -L"$task_site/libkvikio/lib64" -L"$task_site/rapids_logger/lib64" -L/usr/local/cuda/lib64 \
 -lcuvs -lrmm -lkvikio -lrapids_logger -lcudart -o "$task_dir/offline_builder"
