# Parent CAGRA reproduction

Run on `cloudsys02.engr.uconn.edu`. Existing large source data and native index remain in place. Choose a **fresh** output directory; endpoint refuses to overwrite. Use only an idle GPU1 and retain time-stamped compute-PID samples, as in `run_isolated.py`. Do not stop other users' jobs. Source hashes, native parameters and loaded libraries are in each archived config.

```bash
ann_root=/home/kec23008/hbf-architecture-minimal-2026-11-24
ann_out="$ann_root/shared/reproduce-cagra-$(date +%Y%m%d-%H%M%S)"
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE \
LD_LIBRARY_PATH=/home/kec23008/miniconda3/envs/gpu-anns/lib \
/home/kec23008/miniconda3/envs/gpu-anns/bin/python "$ann_root/shared/cagra_endpoint.py" \
 --index "$ann_root/shared/cagra-native-vpq256/index.bin" \
 --candidate-root "$ann_root/shared/cagra-candidates-v2" \
 --selected "$ann_root/shared/cagra-candidates-v2/selected.json" \
 --refine fused --cache trained --visible-bytes-per-second 0 \
 --start 512 --count 4096 --repeats 3 --out "$ann_out"
```

For the exact ablations, use another fresh output directory and change only:

- no-device-cache: `--cache none`;
- artificial supply condition: `--visible-bytes-per-second 500000000`;
- quality R128: `--selected "$ann_root/shared/cagra_quality128.json"`.

These commands use the host-RAM/PCIe endpoint and common readonly prefault, not NVMe or HBF. RMM pool-reserved allocations are included in the8GiB limiter. `initial_context` is the historical field name for initial **whole-device** used bytes; it does not identify context ownership. Require normal baseline and monitor other processes.

`run_isolated_jobs.py` is the exact archived sequential suite; its fixed destinations already exist and must not be overwritten. `run_isolated.py` contains the sampling wrapper. `isolated_suite.log` and per-case `config.json`, `summary.json`, `timeline.jsonl`, `rep*.ids.npy`, `rep*.dist.npy`, `rep*.candidates.npy` preserve the completed measurement. `COMPARISON.json` condenses those summaries.

For the128query diagnostic, wrap the same endpoint with `ANN_CUDA_PROFILE=1` and `nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop`, set `--count 128 --repeats 1`, and choose fresh output/profile paths. Export to SQLite with `nsys export --type sqlite`. `../c/analyze_gpu_intervals.py` and the independent `../review/profile_bound_audit.py` show exact interval-union reconstruction. Profiling wall time is kept separate from unprofiled throughput.

Input/GT hashes and CPU-FP64 corpus spot checks: `ground_truth_check.json`. Native construction: `cagra_resident.py`, `cagra_build.json`; native candidate tuning: `cagra_candidates.py` plus remote `cagra-candidates-v2/`. Offline build is separately budgeted and is not a serving measurement.
