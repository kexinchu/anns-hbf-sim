#!/usr/bin/env bash
# Run from the project root with the shared strict256 GPU runtime and corpus.
set -euo pipefail
src=experiments/laion-ivf-rabitq/scale256/strongnvme
source experiments/laion-ivf-rabitq/scale256/strongdram/env.sh
export ANN_NVME_DIR="${ANN_NVME_DIR:-$PWD/build/laion-ivf/scale/data}"
mkdir -p build/strongnvme
g++ -O3 -Wall -Wextra -shared -fPIC "$src/rolling.cpp" -o build/strongnvme/rolling.so
mkdir -p build/strongdram build/strongnvme/cpu
g++ -O3 -march=native -fopenmp -shared -fPIC experiments/laion-ivf-rabitq/scale256/strongdram/host.cpp -o build/strongdram/host.so
.venv/bin/python "$src/tune.py" 1 10 30
for n in 1 10 30; do
    flock build/laion-ivf/scale/data/30m.gpu.lock .venv/bin/python "$src/benchmark.py" "$n"
    flock build/laion-ivf/scale/data/30m.gpu.lock .venv/bin/python "$src/cpu.py" "$n"
done
