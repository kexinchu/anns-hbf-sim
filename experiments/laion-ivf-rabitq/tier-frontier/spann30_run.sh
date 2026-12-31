#!/usr/bin/env bash
# Run from the repository root after the global SPANN postings have been materialized.
set -euo pipefail
source experiments/laion-ivf-rabitq/tier-frontier/graph30/env.sh
target=experiments/laion-ivf-rabitq/tier-frontier
flock build/laion-ivf/scale/data/30m.gpu.lock .venv/bin/python -u "$target/spann30_query.py" \
    --repeat 2 --probes 8 16 24 28 30 31 32 33 34 35 36 38 40 44 48 56 64 96
.venv/bin/python "$target/spann30_check.py"
