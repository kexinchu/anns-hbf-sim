#!/usr/bin/env bash
set -eu
cd /dev/shm/kec23008-anns-distance-shapes-20261119/activity
export TMPDIR=/dev/shm/kec23008-anns-distance-shapes-20261119/t2i/tmp
/usr/bin/g++ -std=c++17 -O2 -Wall -Wextra -fPIC -shared -pthread activity.cpp -I/usr/local/cuda-12.4/targets/x86_64-linux/include -L/usr/local/cuda-12.4/targets/x86_64-linux/lib -Wl,-rpath,/usr/local/cuda-12.4/targets/x86_64-linux/lib -lcupti -o libactivity.so
sha256sum activity.cpp activity.py libactivity.so /usr/local/cuda-12.4/targets/x86_64-linux/include/cupti_activity.h /usr/local/cuda-12.4/targets/x86_64-linux/lib/libcupti.so > build-sha256.txt
