#!/usr/bin/env bash
set -uo pipefail
cd /home/kexin/ivf-shared-layout-2026-11-18
exec 9>native_validation.lock
flock -n 9 || exit 1
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then exit 2; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
failed=0
for spec in '6 50000 sample64_6_cuvs_arbitrary_v1' '8 20000 sample64_8_cuvs_arbitrary_repair8_16_v1'; do
  read -r bits width tag <<< "$spec"
  if /home/kexin/GPU-CPU-ANNS/.venv/bin/python test_ordinary_serving_arbitrary_ties.py \
    --bits "$bits" --method cuvs --widths "$width" --phase sample64 \
    --driver-reserve-mib 8 --rmm-limit-mib 16 --repeats 3 \
    --manifest resident8/ordinary_entrypoint_performance_membership.json \
    --tag "$tag" > "resident${bits}/ordinary_${tag}.log" 2>&1; then
    echo "COMPLETE bits=$bits"
  else
    echo "FAILED bits=$bits; preserved unchanged" >&2
    failed=1
  fi
done
exit "$failed"
