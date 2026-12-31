#!/usr/bin/env bash
set -euo pipefail
N=experiments/E040_sg3-sustain
run=$1
origin=$2
mode=$3
deadline=$((SECONDS+800))
for rep in 0 1
do
  file="$N/results/$origin/raw/$mode-r$rep/receipt.json"
  while [[ ! -s "$file" ]]; do
    if [[ $SECONDS -ge $deadline ]] || grep -q '"status": "failed"' "$N/results/$origin/run.json"; then exit 1; fi
    sleep 3
  done
  .venv/bin/python -B -c 'import json,sys; assert json.load(open(sys.argv[1]))["returncode"]==0' "$file"
done
.venv/bin/python -B "$N/gpu/run.py" "$run" "$origin" "$mode-r0" "$mode-r1"
