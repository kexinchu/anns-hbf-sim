#!/bin/bash
set -e
P=/home/kec23008/hbf-gemm-layout-2026-11-20
cd /home/kec23008/hbf-cutlass-2026-11-19
for spec in baseline:h8:-1 compact:h8:4 padded:g8:4 transpose:t4:1; do
 IFS=: read -r label family variant <<< "$spec"
 sudo -n env CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8 FAMILY="$family" VARIANT="$variant" /usr/local/bin/ncu --target-processes all --kernel-name 'regex:mainloop|cutlass_grouped' --launch-skip 1 --launch-count 1 --section SpeedOfLight --section LaunchStats --section Occupancy --section SchedulerStats --section WarpStateStats --section InstructionStats --section MemoryWorkloadAnalysis --force-overwrite -o "$P/$label" /home/kec23008/miniconda3/envs/gpu-anns/bin/python "$P/profile.py" > "$P/${label}_capture.log" 2>&1
 /usr/local/bin/ncu --import "$P/$label.ncu-rep" --page raw --csv > "$P/${label}_raw.csv"
 /usr/local/bin/ncu --import "$P/$label.ncu-rep" --page details > "$P/${label}_details.txt"
done
