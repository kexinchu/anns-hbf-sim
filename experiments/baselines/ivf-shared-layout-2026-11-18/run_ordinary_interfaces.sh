#!/usr/bin/env bash
set -euo pipefail
cd /home/kexin/ivf-shared-layout-2026-11-18
exec 9>native_validation.lock
flock -n 9
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
  echo 'GPU is occupied; refusing interface launch' >&2
  exit 1
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for spec in '6 custom 50000 8 0' '8 custom 20000 8 0' '6 cuvs 50000 8 16' '8 cuvs 20000 2 6'; do
  read -r bits method width driver rmm <<< "$spec"
  /home/kexin/GPU-CPU-ANNS/.venv/bin/python test_ordinary_serving.py \
    --bits "$bits" --method "$method" --widths "$width" --phase interface \
    --driver-reserve-mib "$driver" --rmm-limit-mib "$rmm" --repeats 3 \
    --manifest resident8/ordinary_entrypoint_performance_membership.json \
    --tag "interface${bits}_${method}_v1" \
    > "resident${bits}/ordinary_interface${bits}_${method}_v1.log" 2>&1
done
