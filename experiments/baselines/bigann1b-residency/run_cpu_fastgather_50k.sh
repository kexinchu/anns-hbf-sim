#!/bin/sh
cd /data/bigann1b-gate || exit 1
for rate in 1 2; do
  for seed in 41231 41232 41233; do
    name=cpu-fastgather-50k-${rate}-${seed}
    if test -f "$name.exit" && test "$(cat "$name.exit")" = 0 && test -f "timing-cpu-fastgather-50k-residual-317-${rate}-${seed}.npz"; then continue; fi
    vmstat 5 > "$name.vmstat" &
    monitor_pid=$!
    OPENBLAS_NUM_THREADS=1 /home/kexin/GPU-CPU-ANNS/.venv/bin/python -u cpu_fastgather_50k.py 317 "$rate" "$seed" > "$name.log" 2>&1
    result=$?
    kill "$monitor_pid"
    wait "$monitor_pid" 2>/dev/null
    echo "$result" > "$name.exit"
    test "$result" = 0 || exit "$result"
  done
done
