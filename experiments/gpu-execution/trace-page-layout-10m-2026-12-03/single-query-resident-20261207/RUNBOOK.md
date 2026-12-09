# Reproduce on the authorized server

Remote directory: `/dev/shm/single-query-resident-kec-20261207`.
Python: `/home/kec23008/miniconda3/envs/gpu-anns/bin/python`.
Only GPU0 is selected by the scripts. Guards reject other GPU0 compute processes. The full backend additionally requires >24GiB free at entry and limits the CuPy pool to16GiB. Do not run these groups concurrently.

```sh
/usr/local/cuda/bin/nvcc -O3 -lineinfo -std=c++17 -arch=sm_86 --cubin resident.cu -o resident.cubin
# Requires archived reference/ module and original dataset paths (see prepare.py).
nice -n 19 /home/kec23008/miniconda3/envs/gpu-anns/bin/python prepare.py
/home/kec23008/miniconda3/envs/gpu-anns/bin/python run.py --edge
/usr/local/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode 97 /home/kec23008/miniconda3/envs/gpu-anns/bin/python run.py --edge
/usr/local/cuda/bin/compute-sanitizer --tool synccheck --error-exitcode 98 /home/kec23008/miniconda3/envs/gpu-anns/bin/python run.py --edge
nice -n 19 ionice -c 3 /home/kec23008/miniconda3/envs/gpu-anns/bin/python run.py --full-backing
/usr/local/bin/nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o resident_timeline_full /home/kec23008/miniconda3/envs/gpu-anns/bin/python run.py --profile --full-backing
sudo -n nice -n 19 /usr/local/bin/ncu --clock-control none --cache-control all --replay-mode kernel --kernel-name-base function --kernel-name resident --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section SchedulerStats --section WarpStateStats --metrics dram__bytes_read.sum,dram__bytes_write.sum,sm__inst_executed_pipe_tensor_op_hmma.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct --export resident_counters_full /home/kec23008/miniconda3/envs/gpu-anns/bin/python run.py --profile --full-backing
```

Normal timing includes device state reset; profiler selects resident search only. Profiling writes separate resource/backend records and does not overwrite full timing. No global profiling permission setting or clock lock is changed. Dataset fingerprints and evidence limits are in REPORT.md; this is a device-resident raw-page service, not a physical HBF measurement.
