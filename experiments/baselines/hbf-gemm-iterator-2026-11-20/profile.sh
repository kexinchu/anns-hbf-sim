#!/bin/bash
set -e
P=/home/kec23008/hbf-gemm-iterator-2026-11-20
cd /home/kec23008/hbf-cutlass-2026-11-19
for family in "$@"; do
 sudo -n env CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8 FAMILY="$family" /usr/local/bin/ncu --target-processes all --kernel-name 'regex:cutlass_grouped' --launch-skip 1 --launch-count 1 --section SpeedOfLight --section LaunchStats --section Occupancy --section SchedulerStats --section WarpStateStats --section InstructionStats --section MemoryWorkloadAnalysis --force-overwrite -o "$P/$family" /home/kec23008/miniconda3/envs/gpu-anns/bin/python "$P/profile.py" > "$P/${family}_capture.log" 2>&1
 /usr/local/bin/ncu --import "$P/$family.ncu-rep" --page raw --csv > "$P/${family}_raw.csv"
 /usr/local/bin/ncu --import "$P/$family.ncu-rep" --page details > "$P/${family}_details.txt"
done
