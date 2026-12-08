> This file documents the preserved 8-bit control. The completed 9-bit result, GPU PID monitoring, and final comparison are in [RESULTS.md](RESULTS.md): recall0.97443848,2792.86/2806.69QPS, zero external raw reads, serving peak6,121,777,411B.

# Native resident-only baseline: independently measured

At the current LAION10M / 8GiB serving budget, external raw-vector refinement is **not required** to reach recall@10≥0.96. Native author IVF-RaBitQ with8 bits/dimension,4096 lists,QUANT4,nprobe2048,B128 achieved **recall0.96767578125** on held-out queries512:4608. Query bootstrap95% interval is[0.9659661865,0.9693115234]. Configuration was frozen using only queries0:512.

Two measured passes reached **2597.72 and2596.25 QPS**, counting input-query H2D, native search, output-ID D2H, and synchronization. A complete unmeasured pass warmed the exact configuration. The driver saved result IDs only from the final pass; the reported recall and output-ID audit independently verify that saved pass, not every timing repetition. This is a saturated batch-window measurement: at most128 queries are ready, and the next batch is admitted after completion. Median batch service time was **49.142ms**; throughput reciprocal must not be presented as individual query latency. No external raw data is read during serving, and no HBF hardware is involved.

Observed RMM peak was5,495,548,419 bytes, within an8GiB-minus64MiB serving limiter. CUDA context is separate; observed total device increase after context initialization was5,429,526,528 bytes. Build used25,989,509,128 peak bytes and14.9853 seconds, charged separately. Serialized8-bit index is retained remotely; no20GB base-file duplicate was created.

The7-bit configuration did not reach the preset tune safety margin0.965 in the tested native modes/nprobe range.8-bit was therefore tested before inspecting the held-out cohort. All7-bit results and invalid earlier tuning remain available. No parameter was changed after the8-bit held-out result.

This is a strong compatible resident baseline, **not evidence that it is the fastest system**. Compressed GPU graph search plus terminal refinement may be faster. It establishes a feasible point only at10,004,480 vectors/8GiB (~859 bytes per vector), and does not establish the same feasibility at1B/80GiB (~86 bytes per vector).

Evidence: `rabitq-evidence/unified/frozen.json`, `test-summary.json`, `test_b8/m2_p2048_B128.csv`, `test_b8/m2_p2048_B128.i64`, and `test8.log`. Actual loaded CUDA-library paths are recorded in frozen.json/logs. Source commit33d1de70fba2bd86390ea5915c62917c3a85c2ff; clean driver SHA256507c7263ed7d869b221e68ce22d35d55e2363933fe62fc78fec092eeb2cf7160.

Reproduce oncloudsys02 from `/home/kec23008/hbf-architecture-minimal-2026-11-24/a/rabitq/unified` using the preserved binary and frozen parameters. Driver refuses to overwrite existing search files; use a fresh directory with symlinks to the saved index and inputs. Set CUDA_VISIBLE_DEVICES=1,OMP_NUM_THREADS=6,OPENBLAS_NUM_THREADS=1,NVIDIA_TF32_OVERRIDE=0,LD_LIBRARY_PATH=/home/kec23008/miniconda3/envs/gpu-anns/lib. Command: `../rabitq_laion test 8 2 2048 128`.

The author `index_params` inherits the default metric `L2Expanded` from `common.hpp:112`; the driver does not override it. Both exact headers and hashes are archived in `rabitq-source-provenance/default_l2_evidence.json`. Supported code rates extend to9 bits; this experiment is a tuned8-bit feasible resident point, not an exhaustive optimality claim over every supported codec.
