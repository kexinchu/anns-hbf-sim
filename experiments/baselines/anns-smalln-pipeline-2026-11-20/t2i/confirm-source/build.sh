#!/usr/bin/env bash
set -euo pipefail
cd /dev/shm/kec23008-anns-smalln-pipeline-20261120/t2i
export TMPDIR="$PWD/tmp"
mkdir -p tmp cupy-cache cuda-cache xdg-cache
for mode in smalln smalln_resources; do
 /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 --fmad=true --ptxas-options=-v -Xcompiler=-fPIC -shared -I/home/kec23008/third_party/cutlass-v3.9.2/include cutlass_${mode}.cu -o libcutlass_${mode}.so > build_${mode}.log 2>&1
done
sha256sum *.cu *.so > build-sha256.txt
