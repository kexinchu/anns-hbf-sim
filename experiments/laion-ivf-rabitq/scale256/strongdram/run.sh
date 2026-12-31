#!/usr/bin/env bash
set -euo pipefail
src=experiments/laion-ivf-rabitq/scale256/strongdram
mkdir -p build/strongdram
.venv/bin/python -m pip install --no-deps --target build/strongdram/python cupy-cuda12x==13.6.0 fastrlock==0.8.4
.venv/bin/python -m pip install --no-deps --target build/strongdram/rapids librmm-cu12==26.8.0 libraft-cu12==26.8.0 libcuvs-cu12==26.8.1
source "$src/env.sh"
g++ -O3 -march=native -fopenmp -fPIC -shared "$src/host.cpp" -o build/strongdram/host.so
for action in service load; do
 for size in 1 10; do
    flock build/laion-ivf/scale/data/30m.gpu.lock .venv/bin/python -u "$src/runner.py" "$size" "$action"
 done
done
.venv/bin/python "$src/report.py"
