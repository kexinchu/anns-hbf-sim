#!/bin/bash
set -eu
cd /home/kexin/native-anns-io-diagnosis-20261118
# Same Poisson seed/cohort in each A/B pair, reversed order for the second pair.
# A: original shared blocking path at depth16/cache0.
# B: ordinary per-disk batched fixed-file/fixed-buffer I/O, depth32 + 1GiB LRU.
# This whole-combination comparison is separate from matched depth controls.
bash run_phase.sh load_shared1_v1 --phase load --backend 0 --inflight 16 --rates 35 --duration 120 --seed 20261121
bash run_phase.sh load_optimized1_v1 --phase load --backend 4 --inflight 32 --cache-mb 1024 --rates 35 --duration 120 --seed 20261121
bash run_phase.sh load_optimized2_v1 --phase load --backend 4 --inflight 32 --cache-mb 1024 --rates 35 --duration 120 --seed 20261122
bash run_phase.sh load_shared2_v1 --phase load --backend 0 --inflight 16 --rates 35 --duration 120 --seed 20261122
