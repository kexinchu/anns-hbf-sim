#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR=/dev/shm/kec23008-anns-smalln-pipeline-20261120/tmp
mkdir -p "$TMPDIR"
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_86 --shared -Xcompiler -fPIC -Xptxas=-v -I/home/kec23008/third_party/cutlass-v3.9.2/include -I/home/kec23008/third_party/cutlass-v3.9.2/tools/util/include smalln.cu -o libsmalln.so
sha256sum smalln.cu libsmalln.so reference_kernels.cu convert.cu > build-sha256.txt
