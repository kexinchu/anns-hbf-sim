# Reproduce v23

Use an isolated directory on cloudsys02.engr.uconn.edu with the same original dataset and model dependencies. Do not overwrite archived runs. GPU1 is selected only through guard.py (UUID GPU-474505f8-4b3d-0ba7-65de-8014425baee0); a foreign compute PID aborts the measurement.

1. Link queries.f32 to `/dev/shm/hbf-page-paths-10k-v21-20261207/queries.f32` (10176 rows). Run the existing GPU Faiss environment to compute exhaustive ground truth, or reuse verified gt.u32/ground_truth.npz:
   `python3 guard.py /home/kec23008/miniconda3/envs/gpu-anns/bin/python ground_truth.py >gt.log 2>&1`
2. Run `OPENBLAS_NUM_THREADS=1 python3 quality_replay.py >quality.log 2>&1`. The original beam128 quality point is retained, and one shared beam256 configuration must pass the95% gate.
3. `bash build_gpu.sh`. This compiles the backend with nvcc -O3, sm_86, --fmad=false and the existing Faiss bounded block selector. build.sh links the original hbf-anns-sim/HBXim adapters/libraries.
4. `python3 -u run_v23.py >run.log 2>&1`. This runs correctness/stress cases, then the fixed384 full searches, then independent CPU and physical-ledger audits. CHECKED indicates completion of those audits. Do not run CPU data analysis or another GPU job concurrently with formal timing.
5. `python3 postcheck.py >postcheck.log 2>&1` reconstructs measured host-notification service, verifies matched paths/quality/budgets, and emits summary.json and FINAL_ACCEPTANCE.json. `python3 report.py` produces REPORT.md.
6. `python3 collect.py >collect.log 2>&1` fingerprints code/inputs/runtime dependencies and archives artifacts after measurement and validation have ended.

Use the final top8_fused.cuh, not the retained serial/linear prototypes. No modes or parameter ranges are swept: modes0/10/12 are controls and the fixed new rule; B1/B8, two rotated repetitions, q5000..5031. q5032..5039 are smoke only. Very large latencies in stress-late/frames/smallbatch are deliberately injected correctness cases, never formal results.

Source graph/order/inverse remain under `/home/kec23008/hbf-blockgraph-2026-11-24`; FP32 base is `/dev/shm/hbf_gemm25m_base.f32`, first10M rows. Simulator dependencies are under `/tmp/anns-cagra-closure-20261202`, and the shared physical HBF object is `/dev/shm/hbf-batch8-v11-20261204/hbf_device.o`. Their fingerprints are recorded by collect.py. Query source and split are inherited from v21 and described in PROTOCOL.md.
