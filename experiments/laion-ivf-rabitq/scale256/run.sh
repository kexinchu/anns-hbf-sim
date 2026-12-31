#!/usr/bin/env bash
# Run from the repository root with the original scale benchmark's 1M/10M
# datasets, pinned cuVS libraries, native reader and HBF simulator installed.
set -euo pipefail
src=experiments/laion-ivf-rabitq/scale256
source "$src/env.sh"
export ANN_NVME_DIR="${ANN_NVME_DIR:-/data/laion-strict256}"
data=build/laion-ivf/scale/data
mkdir -p "$ANN_NVME_DIR" build/laion-ivf/strict256
python "$src/download.py"
python "$src/build_native.py"
python "$src/build30.py"
python "$src/index30.py" 30
for name in 1m.f16 10m.f16 30m.f16 30m.refine.pages; do
    cp -u "$data/$name" "$ANN_NVME_DIR/"
done
sync -f "$ANN_NVME_DIR/30m.f16"
for n in 1 10 30; do
    if [[ $n == 30 ]]; then python "$src/spill.py" "$n"
    else python "$src/service.py" "$n"
    fi
    python "$src/qualify.py" "$n"
    python "$src/confirm_strict.py" "$n"
done
python "$src/report.py"
python "$src/bandwidth.py"
python "$src/matched_bandwidth.py"
python "$src/read_windows.py"
python "$src/figure_bandwidth.py"
