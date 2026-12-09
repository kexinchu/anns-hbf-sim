#!/bin/sh
cd /data/bigann1b-gate || exit 1
for rate in 1 2; do
  for seed in 41231 41232 41233; do
    name=cpu-fastgather-${rate}-${seed}
    if test -f "$name.exit" && test "$(cat "$name.exit")" = 0 && test -f "timing-cpu-fastgather-residual-317-${rate}-${seed}.npz"; then continue; fi
    OPENBLAS_NUM_THREADS=1 /home/kexin/GPU-CPU-ANNS/.venv/bin/python -u cpu_fastgather.py 317 "$rate" "$seed" > "$name.log" 2>&1
    result=$?
    echo "$result" > "$name.exit"
    test "$result" = 0 || exit "$result"
  done
done
