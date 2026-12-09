# GPU grouping and GEMM-epilogue top-10: A6000 end-to-end evidence

## Outcome

GPU grouping is implemented and charged. A genuine FP32 SIMT GEMM tile computes its local top-10 before leaving the kernel, without materializing the full score matrix in global memory. GPU-grouped, shape-bucketed cuBLAS plus direct top-10 remains the faster implementation at B1024 and B2048. Fusion wins modestly at B128. A larger query tile and a register/shared-memory occupancy control do not reverse the B2048 result.

All experiments, compilation, ground-truth generation, statistics and profiler runs occurred on cloudsys02 RTX A6000 GPU1. Local files contain source and copied small evidence only.

## Contract and independence

- Frozen IVF4096/PQ40 index's centroids and list membership; nprobe256; 10M x200 raw FP32 vectors; inner product, FP32 FMA, TF32 disabled. This continues the previous **full-list raw-vector scan** comparison. PQ filtering is not applied in either implementation. It is not a same-work comparison to the earlier 1024-candidate rerank or a reproduction of IVF-RaBitQ.
- 2048 distinct new test vectors from remote `query.test.8M.fbin`; all B128/B1024/B2048 runs use this same population. Exact top10 was generated offline against the same 10M base using GPU exhaustive FP32 search.
- Content-level overlap against historical train/validation/test query arrays is **zero**. An initial ID-disjoint selection contained12 training-content duplicates; its results were excluded and archived remotely under `excluded_training_overlap/`. All main results below come from the regenerated content-deduplicated set.
- Every tested final output has identical top10 sets across implementations. Aggregate recall@10=0.993798828125; fraction of queries with recall>=0.9=0.990234375. This satisfies the previous .95 mean /90% good-query gates.
- Shared32 GiB GPU budget. Highest sampled physical occupancy, including cached allocations/context, was23.61 GiB. B2048 cuBLAS live CuPy allocations16.36 GiB versus fused8.65 GiB; cached memory remaining from the competing method is not an intrinsic fused-memory requirement.
- Ordinary warmed online calls, **not pregrouped CUDA Graph replay**. B128:16 batches x3 repeats per method/mode; B1024:2x3; B2048:1x3. Method order rotates. No clock lock. Query-arrival/batch-formation wait is not included. These sample counts do not support a tail-latency/SLO claim.
- Tile selection uses the first batch for timing calibration; the queries are independent of historical training, but this is not a separate untouched performance-selection holdout. Quality is verified on all2048 queries.

## Implementation

`group` GPU atomics build per-list query/route-position membership. GPU prefix sums allocate query-local candidate-tile output ranges. The cuBLAS path classifies lists into shape buckets on GPU, packs their queries and constructs pointer arrays on GPU. Scalar totals and~480 bucket counts return to the host for allocation and launch sizing; that synchronization and Python bucket dispatch are charged. This is GPU membership grouping, not a fully GPU-driven launch scheduler.

The fused path uses matrix tiles with128 vector columns and8/16/32 query rows, then warp-level top10 selection inside the same kernel. Accumulators are staged in shared memory for the epilogue; only ten scores/IDs per query/tile reach global memory. It is a custom SIMT implementation, **not** an optimized cuBLAS/CUTLASS epilogue and not a Tensor Core kernel. Both methods use the same hierarchical final merge. A64-query-row tile is a separate control.

Offline fixed-index packing and initial index installation are excluded as index construction. Query H2D, coarse routing, GPU grouping and scratch preparation, GEMM/local selection, final merge, and result D2H are included from CPU queries to CPU global result IDs. Warm allocator pools are used; cold JIT/allocator initialization is not service latency.

## Resident-index end-to-end

| Batch | GPU-grouped cuBLAS + top10 | Fused epilogue | cuBLAS QPS | cuBLAS useful end-to-end TFLOP/s |
|---:|---:|---:|---:|---:|
|128|26.493 ms|23.028 ms, tile16|4,831|1.122|
|1024|61.360 ms|79.824 ms, tile32|16,688|3.876|
|2048|105.113 ms|145.085 ms, tile32|19,484|4.525|

Fusion reduces B128 mean latency by~13%; it loses at larger batches. Increasing B1024->2048 raises cuBLAS throughput~17% while batch latency rises~71%. Do not infer a better online response-time SLO from this throughput increase.

B2048 further paired controls on the same independent queries:

| Control | cuBLAS wall | Fused wall | Outcome |
|---|---:|---:|---|
|tile32 vs tile64|104.487 ms|144.492 /163.108 ms|Larger tile loses|
|tile32, min3 resident blocks + shared carveout100|104.947 ms|138.311 ms|Improves fusion, still loses|

The occupancy-control compiled kernel uses80 registers/thread and32 bytes local storage, versus102 registers/thread in the original. Setting min-blocks/carveout expresses a resource request; achieved occupancy of this tuned variant was not separately profiled. All paired-control top10 sets match.

## Phase costs, ordinary resident calls

CUDA-event intervals include the real submission dependencies/host gaps between stage boundaries; wall time is the end-to-end primary metric. The following are not isolated precomputed graph kernels.

| B2048 phase | cuBLAS | fused tile32 |
|---|---:|---:|
|Input query transfer|0.348 ms|0.215 ms|
|Coarse route|0.767 ms|0.741 ms|
|GPU grouping + buffer/metadata preparation|1.710 ms|0.418 ms|
|GEMM + local top10|92.062 ms|134.050 ms|
|Final merge|10.139 ms|9.561 ms|
|Result transfer|0.071 ms|0.077 ms|

Grouping is now a small part of the endpoint. Final merge is a measurable~10 ms cost, but eliminating it alone cannot close the large remaining compute-stage gap. Unlike the earlier Python grouping prototype, hundreds of milliseconds/seconds of uncharged preprocessing are absent.

The cuBLAS bucket padding adds61.1% query/vector arithmetic at B2048. Fused tile32 adds16.6% query/vector padding plus4% reduction-dimension padding (200->208), about21.2% combined. `summary.json` corrects this dimension-padding accounting; the raw `padded_flops` field counts only query/vector padding. These are static FMA-work estimates, not hardware-instruction measurements. Useful TFLOP/s always counts only original query-vector dot products. The cuBLAS compute+selection stage reaches5.167 useful TFLOP/s; the end-to-end endpoint reaches4.525. Neither can be compared as a pure FMA kernel against38.7 without acknowledging selection and other work.

## Transfer-inclusive stress control

Both methods also refresh the same complete prepacked pinned-host index into the same GPU buffer on every batch. This deliberately transfers about8 GB regardless of requested lists. It is a reproducible PCIe stress control, **not a real HBF experiment, not an optimal demand-paged transfer policy, and not necessary for this index under the32 GiB budget**. Disk reads and offline host packing are not included.

| Batch | cuBLAS endpoint | fused endpoint | H2D refresh portion |
|---:|---:|---:|---:|
|128|342.378 ms|339.237 ms|~317 ms|
|1024|389.234 ms|406.242 ms|~329 ms|
|2048|435.123 ms|474.884 ms|~331 ms|

B128's resident fusion gain shrinks below1% of this transfer-inclusive endpoint. This demonstrates sensitivity to actual transfer cost under the stated stress setup; it does not demonstrate an HBF bottleneck transition.

## Profiler: what actually limits this implementation

B2048 fused32, Nsight Compute replay:

- DRAM60.30 GB/s,8.27% reported DRAM throughput; L2 hit81.54%.
-102 registers/thread;26.62 KB static shared memory/block. Register and shared-memory limits each permit2 blocks/SM; achieved occupancy32.82%.
-55.64% scheduler cycles have no eligible warp;0.44 issued warp/scheduler/cycle. L1/TEX throughput65.38%; SM throughput57.81% (this metric is **not FP32 arithmetic utilization**).
- Replay duration166.66 ms is not the ordinary benchmark's134 ms compute-stage interval. Replay/clocks alter timing; use counters diagnostically, not as end-to-end performance.

Largest-padded-work cuBLAS bucket only (not the whole pipeline): L1/TEX82.13%, DRAM240.86 GB/s, L2 hit89.95%, achieved occupancy41.38%,0.67 issued warp/scheduler/cycle. This supports a local on-chip data-path/issue limitation for that bucket, not global DRAM saturation. Sampling this one bucket cannot establish the bottleneck of every bucket or the whole endpoint. No sampled-PC stall breakdown was collected, so specific stall attribution beyond these counters is not proven.

The negative fusion result is primarily an implementation/resource-efficiency tradeoff: it avoids score materialization and reduces live memory, but its GEMM execution is weaker. The larger-tile and occupancy controls exclude two simple fixes as sufficient reversals, not all possible fused implementations. A tuned library-quality epilogue or different execution precision could change the result and remains an engineering baseline to assess.

## Remaining justified conclusions

1. GPU grouping overhead was real and is now small; it is not the remaining dominant issue.
2. Larger batches provide reuse but diminishing throughput returns. Query arrival/queueing cost must be evaluated before accepting2048 in an online system.
3. This raw-list endpoint is limited by matrix-shape/implementation efficiency, padding, on-chip execution and selection/merge costs, not by exhausted rated FP32 FLOPs alone. The evidence does not justify promising38.7 useful end-to-end TFLOP/s.
4. Where data actually must cross PCIe, transfer dominates this stress control. HBF-specific conclusions still require a calibrated HBF model or hardware measurement.
5. No new research novelty is established by combining grouping and fusion. The remaining custom-kernel gap must not be promoted into an intrinsic ANNS limitation or evidence that all strongest existing implementations fail.

## Reproduction and artifacts

Remote directory `/home/kec23008/hbf-gpu-endtoend-2026-11-19`.
Use only remote A6000 with `CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8` and `/home/kec23008/miniconda3/envs/gpu-anns/bin/python`.

Run `prepare.py`, `run.py`, then `audit.py`. `prepare.py` generates offline exact truth and content-deduplicates against historical query arrays. `run.py` performs ordinary complete calls; `audit.py` summarizes all queries and corrects dimension-padding accounting. `tune64.py` and `occupancy_control.py` are separate paired falsification controls. `profile_driver.py` and `profile_cublas.py` reproduce the selected profiler captures. The latter instruments the largest padded-work bucket with NVTX.

Small local artifacts: source, `results.json`, `summary.json`, `data_manifest.json`, control JSONs, profiler reports/details/raw CSV, source hashes, logs and result-ID arrays. The80 MB query/GT/list-ID bundle and raw vectors remain remote. Failed compatibility attempts and the training-overlap run are preserved separately remotely. All final results are from the corrected independent query population.
