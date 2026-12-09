#!/bin/sh
set -eu
cd /home/kexin/ivf-shared-layout-2026-11-18
selector_packages=/home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages
g++ -std=c++20 -O3 -shared -fPIC selector_air_bridge.cpp \
 -I"$selector_packages/libcuvs/include" \
 -I"$selector_packages/libraft/include" -I"$selector_packages/libraft/include/rapids" \
 -I"$selector_packages/librmm/include" -I"$selector_packages/rapids_logger/include" \
 -I"$selector_packages/nvidia/cuda_runtime/include" -I"$selector_packages/nvidia/cuda_nvcc/include" \
 -L"$selector_packages/libcuvs/lib64" -lcuvs \
 "$selector_packages/nvidia/cuda_runtime/lib/libcudart.so.12" \
 -Wl,-rpath,"$selector_packages/nvidia/cuda_runtime/lib" \
 -o selector_air_bridge_v2.so
