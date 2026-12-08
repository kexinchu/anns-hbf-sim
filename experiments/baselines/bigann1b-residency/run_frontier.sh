#!/bin/sh
cd /data/bigann1b-gate || exit 1
export OPENBLAS_NUM_THREADS=1
for mode in cpu gpu; do
  for rate in 1 2; do
    for seed in 41231 41232 41233; do
      stem="timing-$mode-317-$rate-$seed"
      test -f "$stem.npz" && continue
      cat /proc/diskstats > "$stem.disk-before"
      nvidia-smi --query-gpu=memory.used,memory.free,power.draw --format=csv > "$stem.gpu-before"
      ~/GPU-CPU-ANNS/.venv/bin/python -u service.py "$mode" timing 317 "$rate" "$seed" > "$stem.log" 2>&1
      code=$?
      echo "$code" > "$stem.exit"
      cat /proc/diskstats > "$stem.disk-after"
      test "$code" -eq 0 || exit "$code"
    done
  done
done
