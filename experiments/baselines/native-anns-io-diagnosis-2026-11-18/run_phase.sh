#!/bin/bash
# Isolated read-only ANNS experiment. Preserve fatal exit codes and telemetry.
set -u
cd /home/kexin/native-anns-io-diagnosis-20261118
tag=$1
shift
test ! -e "${tag}.exit" || exit 90
python3 device_telemetry.py --output "${tag}.devices.jsonl" --seconds 1800 > "${tag}.telemetry.log" 2>&1 & monitor=$!
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu --format=csv -l 1 > "${tag}.gpu" & gpu_monitor=$!
cleanup() { kill "$monitor" "$gpu_monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; }
trap cleanup EXIT
timeout 1500 /home/kexin/GPU-CPU-ANNS/.venv/bin/python run_diagnosis.py --tag "$tag" "$@" > "${tag}.log" 2>&1
result=$?
printf '%s\n' "$result" > "${tag}.exit"
exit "$result"
