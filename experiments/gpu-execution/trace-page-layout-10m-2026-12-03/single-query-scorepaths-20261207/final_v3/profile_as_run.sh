#!/bin/bash
set -eu
cd /dev/shm/single-query-scorepaths-kec-20261207/final_v3
# The Python guard checks GPU0 again before allocations and every query.
unset SEARCH_L || true
export PROFILE_MODES=Ac,B
/usr/local/bin/nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o scorepaths_timeline /home/kec23008/miniconda3/envs/gpu-anns/bin/python run.py --profile --full-backing > nsys.log 2>&1
/usr/local/bin/nsys export --type sqlite -o scorepaths_timeline.sqlite scorepaths_timeline.nsys-rep > nsys_export.log 2>&1
sudo -n nice -n 19 ionice -c 3 /usr/local/bin/ncu --clock-control none --cache-control all --replay-mode kernel --kernel-name-base function --kernel-name resident --import-source yes --section SourceCounters --section WarpStateStats --section MemoryWorkloadAnalysis --section LaunchStats --section Occupancy --metrics dram__bytes_read.sum,dram__bytes_write.sum,sm__inst_executed_pipe_tensor_op_hmma.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed --export scorepaths_source /usr/bin/env PROFILE_MODES=Ac,B /home/kec23008/miniconda3/envs/gpu-anns/bin/python run.py --profile --full-backing > ncu.log 2>&1
/usr/local/bin/ncu --import scorepaths_source.ncu-rep --page raw --csv > source_metrics.csv
/usr/local/bin/ncu --import scorepaths_source.ncu-rep --page source --print-source cuda,sass > source_cuda_sass.txt
PY
ssh -o BatchMode=yes cloudsys02.engr.uconn.edu 'tail -6 /dev/shm/single-query-scorepaths-kec-20261207/final_v3/gate_full.log'