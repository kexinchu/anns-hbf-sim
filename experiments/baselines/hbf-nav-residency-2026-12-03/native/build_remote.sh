#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test "$(hostname -s)" = cloudsys02
if [ ! -d fork ]; then
  cp -a /home/kec23008/hbf-architecture-minimal-2026-11-24/b/gustann fork
  cp -a /home/kec23008/hbf-architecture-minimal-2026-11-24/b/revisions/formal-affinity-v4/src/. fork/src/
fi
cp -a overlay/. fork/src/
cmake -S fork -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_FLAGS=-DCOPY_DATA > configure-final.log 2>&1
cmake --build build --target gustann index_loader -j 8 > build-final.log 2>&1
g++ -O2 -std=c++17 -DSPDLOG_COMPILED_LIB -I fork/src -I fork/deps/spdlog/include -I /usr/local/cuda/include overlay/driver.cpp -o driver.new build/src/libgustann.a build/src/io/libindex_loader.a build/deps/spdlog/libspdlogd.a -L/usr/local/cuda/targets/x86_64-linux/lib/stubs -L/usr/local/cuda/targets/x86_64-linux/lib -lcudadevrt -lcudart_static -lrt -lpthread -ldl > link-final.log 2>&1
mv driver.new driver
sha256sum driver > driver.sha256
