#!/bin/bash
set -euo pipefail
test "$(hostname -s)" = cloudsys01
task_s=/dev/shm/hbf-nav-budget2g-kec23008-20261203
task_site=$task_s/cuvs2610/lib/python3.13/site-packages
task_paths=$task_s/trace-build004:$task_s/trace-toolchain/lib:$task_site/librmm/lib64:$task_site/libkvikio/lib64:$task_site/rapids_logger/lib64:/usr/local/cuda/lib64:/lib/x86_64-linux-gnu
for task_path in "$task_site"/nvidia/*/lib; do task_paths=$task_paths:$task_path; done
export LD_LIBRARY_PATH=$task_paths
"$task_s/trace-toolchain/bin/x86_64-conda-linux-gnu-g++" \
 "$task_s/trace-build004/serve_mapped_trace_bridge.o" \
 -L"$task_s/trace-build004" -L"$task_site/librmm/lib64" \
 -L"$task_site/libkvikio/lib64" -L"$task_site/rapids_logger/lib64" \
 -L/usr/local/cuda/lib64 -L/usr/local/cuda/lib64/stubs \
 -Wl,-rpath,"$task_paths" -Wl,-rpath-link,"$task_paths" \
 -shared -lcuvs -lrmm -lkvikio -lrapids_logger -lcudart -lcuda \
 -o "$task_s/trace-build004/libserve_mapped_trace_bridge.so"
ldd "$task_s/trace-build004/libserve_mapped_trace_bridge.so"
sha256sum "$task_s/trace-build004/libserve_mapped_trace_bridge.so" "$task_s/trace-build004/libcuvs.so"
