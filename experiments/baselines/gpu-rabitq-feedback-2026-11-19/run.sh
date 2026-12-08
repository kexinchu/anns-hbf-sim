#!/bin/bash
set -eu
cd /home/kexin/gpu-rabitq-feedback-20261119
export LD_LIBRARY_PATH=$(find /home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages/nvidia -mindepth 2 -maxdepth 2 -name lib -type d | paste -sd:):${LD_LIBRARY_PATH:-}
exec "$@"
