#!/usr/bin/env bash
set -uo pipefail
cd /home/kexin/ivf-shared-layout-2026-11-18
exec 9>native_validation.lock
flock -n 9 || exit 1
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then exit 2; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
failed=0
for spec in '6 custom 50000 8 0' '8 custom 20000 8 0' '6 cuvs 50000 8 16'; do
  read -r bits method width driver rmm <<< "$spec"
  if /home/kexin/GPU-CPU-ANNS/.venv/bin/python test_ordinary_serving.py \
    --bits "$bits" --method "$method" --widths "$width" --phase sample64 \
    --driver-reserve-mib "$driver" --rmm-limit-mib "$rmm" --repeats 3 \
    --manifest resident8/ordinary_entrypoint_performance_membership.json \
    --tag "sample64_${bits}_${method}_v1" \
    > "resident${bits}/ordinary_sample64_${bits}_${method}_v1.log" 2>&1; then
    echo "COMPLETE bits=$bits method=$method"
  else
    echo "FAILED bits=$bits method=$method; preserved unchanged" >&2
    failed=1
  fi
done
exit "$failed"
