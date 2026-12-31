#!/usr/bin/env bash
# Reproduce on the same machine using the existing pinned native build and 1M truth.
set -euo pipefail
src=experiments/laion-ivf-rabitq/scale
out=build/laion-ivf/scale
source "$src/env.sh"
mkdir -p "$out/data" "$out/results"
g++ -O3 -shared -fPIC "$src/page_io.cpp" -o "$out/disk.so"
python "$src/build_large.py"
python "$src/capacity.py"
python "$src/fetch.py"
for shard in 2 3 4 5 6 7 9 10 11; do
    printf -v name '%03d' "$shard"
    if [[ ! -f "$out/data/$name.index" ]]; then python "$src/prepare.py" encode "$shard"; fi
done
if [[ ! -f "$out/data/10m.bin" ]]; then python "$src/prepare.py" merge; fi
for count in 1 10; do
    if [[ ! -f "$out/data/${count}m.gt.npy" ]]; then python "$src/prepare.py" exact "$count"; fi
    python "$src/bench.py" "$count"
    python "$src/load.py" "$count"
    python "$src/confirm.py" "$count"
done
python "$src/bench.py" 1 --vram-exact
python "$src/load.py" 1 vram-exact
python "$src/confirm.py" 1 vram-exact
python "$src/figure.py"
