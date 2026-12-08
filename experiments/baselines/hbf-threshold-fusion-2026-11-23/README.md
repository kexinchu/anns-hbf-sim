# Safe threshold epilogue fusion — A6000, B=2048

2026-11-23. Experiments, profiling, statistics and HTML generation ran remotely on cloudsys02 GPU 0 (RTX A6000). Text2Image10M, D=200, FP32, IVF4096, nprobe=256, k=10; identical frozen index, batch and candidates, TF32 disabled, 32 GiB budget.

## Result

12 alternating repetitions, unprofiled full endpoint, including transfer, routing, grouping, seed work, selection and result transfer:

| Path | Mean ms | Sample SD ms | Useful TFLOP/s |
|---|---:|---:|---:|
| Frozen original GEMM + official whole-list cuVS selection | 45.985 | 0.658 | 10.344 |
| Previous exact per-128 epilogue top-k fusion | 81.223 | 0.437 | 5.856 |
| Same seed threshold, full-score materialization then filter | 46.672 | 0.807 | 10.192 |
| New seed threshold + epilogue filter/compact + exact selection | 37.922 | 0.509 | 12.544 |

New fusion saves 8.064 ms / 17.535% against the frozen baseline (1.213x throughput), 53.312% latency against previous fusion. Paired 95% approximate t interval for baseline savings: [7.548,8.579] ms; repeated timings on one batch, not a workload-generalization interval.

All paths: recall@10 0.993798828125 and identical per-query top-10 ID sets to frozen baseline. All stay under the same 32 GiB budget. Useful FLOPs numerator stays 475,681,488,800; additional seed computations are charged in time, not counted as useful work.

## Mechanism and safety

For each probed list, score its first 32 vectors with the original GEMM arithmetic. Merge these seed scores into exact per-query top-10, using the tenth score as a lower bound on the full-set tenth score (higher similarity is better). Recompute all original candidates with the unchanged GEMM main loop; its epilogue compares to this bound and writes surviving score/ID pairs. Final official distributed warp selection returns exact top-10 from survivors. Seed vectors are recomputed, not appended twice.

Seed scores were compared bitwise with the original full GEMM for seed sizes 32/64/128/256: zero mismatches. Retain equality at the threshold. This establishes safe filtering for the tested finite FP32 scores; universal deterministic ID ordering for arbitrary exact ties is not claimed.

Per-query compact capacity is fixed at 8192; detect overflow and rerun the full baseline with all cost charged. Forced capacity=1 returned correct answers in 86.849 ms, including 48.167 ms baseline fallback. Ordinary runs had no overflow. Seed size was selected on this same batch: independent-query performance validation remains outstanding.

## Why it wins

Baseline stages: GEMM 32.288 ms; selection 10.297 ms; merge 0.660 ms.
New stages: seed GEMM 1.831 ms; seed selection/threshold 1.838 ms; filtered GEMM 31.106 ms; final selection 0.062 ms. Seed and grouping costs are included in E2E. Stage CUDA-event intervals can include host gaps; profiler kernel durations are provided separately.

The new method retains 1,585,973 / 1,189,203,722 scores (0.13336%). Main output is 19,031,676 bytes of score+ID payload instead of the baseline 4,756,814,888-byte score matrix. This is logical output payload, not a measured total DRAM traffic ratio. Reserved compact capacity is 201,326,592 bytes; seed scores occupy 67,108,864 bytes. It does not avoid computing the original distances. The post-materialization control does not improve E2E: eliminating score materialization and the separate filter pass matters.

The previous fused kernel performs exact local top-k for every 128 candidates; its distance-plus-selection kernel costs 68.213 ms and final merging costs 10.215 ms. New fusion keeps only cheap filtering in the main epilogue.

## Artifacts and limits

- `threshold_flamechart.html`: interactive four-path GPU timeline, drag to zoom, click kernel details. JavaScript syntax checked remotely; not claimed browser-render tested.
- `threshold.nsys-rep`: native Nsight Systems capture; `threshold.sqlite`, `trace.json`: exported data.
- `summary.json`, `results.json`, `preflight.json`, `overflow_check.json`: exact raw evidence and statistics.
- `threshold.ncu-rep`, `threshold_raw.csv`, `threshold_details.txt`: Nsight Compute replay evidence if present. Replay times are not endpoint results.
- `source_hashes.txt`: implementation hashes; initial and intermediate run logs retained.

This is a successful engineering candidate on the frozen batch, not a novelty claim or an independent-test-set result. No HBF reads were measured. Effective throughput remains far below the 38 TFLOP/s target; main filtered GEMM still takes 31.1 ms, and the original padding/tile work is retained.
