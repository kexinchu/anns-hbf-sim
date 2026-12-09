# Actual kernel activities and observed tile geometry

The CUPTI activity fallback succeeded for all seven requested real-path profiles after a one-kernel/memcpy smoke test. Every log reports zero errors, dropped records and invalid timestamps. T2I outputs/routes match the saved benchmark; BIGANN exact top10 keys match the original reference. No original main benchmark source was changed. GPU1 was released after collection.

These are measured kernel activity durations, distinct from the ordinary CPU-to-result benchmark and from CUDA graph event spans. They include instrumentation effects. Concurrent activity durations may overlap; both their sum and active-interval union are saved. They are not DRAM, SM, FMA or Tensor Core hardware counters.

## T2I full-list scan

One representative held-out batch per condition. Times are sums of actual kernel activities in milliseconds. Candidate matrix excludes the coarse-route GEMM using known source ordering before the `group` kernel.

| Path | Candidate matrix | Local top10 | Final merge | Fused distance + local top10 |
|---|---:|---:|---:|---:|
|B128 fused16|—|—|0.600|21.637|
|B1024 padded bucketed1024|30.944|17.196|0.815|—|
|B1024 exact grouped_fast1024|30.135|19.254|0.853|—|

The combined matrix/selection interval is now resolved with actual activity records. Local selection remains material, but the matrix kernels take more time. Exact grouped eliminates external padding and reduces score storage while achieving a similar overall endpoint to padded bucketed; it does not eliminate tile slack inside the selected library kernel.

The exact grouped path actually launched `cutlass_80_simt_sgemm_grouped_128x128_8x4_align1`. Its recorded launch grid was `[168,1,1]`, block `[128,1,1]`, with 255 registers/thread. The raw record, including the full mangled and demangled names, is retained.

NVIDIA's official pre-SM90 CUTLASS generator formats threadblock names from M, N, K and pipeline stages. Thus the observed `128x128_8x4` corresponds to M128, N128, K8 and four stages under that convention. This is a source-backed interpretation of the cuBLAS-dispatched name; the exact internal generated cuBLAS source is unavailable. [TileDescription generator](https://github.com/NVIDIA/cutlass/blob/v3.5.1/python/cutlass_library/library.py), [GEMM name assembly](https://github.com/NVIDIA/cutlass/blob/v3.5.1/python/cutlass_library/gemm_operation.py).

For the actual profiled B1024 first batch, the real GPU routes yield 593,454,769 useful candidate-query pairs. Summing `ceil(list_size/128) × 128 × ceil(list_query_count/128) × 128` gives 1,402,830,848 matrix tile positions. D200 is divisible by tile K8. Useful work occupies **42.3041% of this geometric capacity**, despite zero API-level matrix padding. This is **not measured hardware utilization or an issued-FMA count**. Loads/stores can be predicated and scheduling can behave differently. The 85,622 logical matrix tiles must not be confused with the 168 launched persistent CTAs.

`observed_kernel_geometry.json` records actual-case geometry separately from conditional applications to other saved batches. Only B1024 lo0 had this grouped kernel independently observed. Other cases are explicitly conditional on selecting the same kernel. Proprietary `ampere_sgemm_*` bucketed names were not assigned unverified tile geometry.

## BIGANN frozen-candidate rerank

B128, R20,000, D128. The input remains uint8; converted paths preserve the original exact integer-distance/top10 contract. These profiles include selected layout conversion, distance and selection. They exclude host transfer, candidate generation and storage.

| Path | Conversion + norms | Distance/matrix | Local top10 | Distance-key conversion | Final merge |
|---|---:|---:|---:|---:|---:|
|fuseddp256|—|0.811 including local top10|included|—|0.025|
|warp_u8|—|0.720|0.435|—|0.025|
|FP16 batched|1.661|0.955|0.435|0.084|0.025|
|FP32 grouped|2.466|3.880|0.435|0.087|0.025|

The FP16 matrix path actually selected `cutlass_80_wmma_tensorop_s161616gemm_f16_16x16_128x1_tn_align8`. This establishes dispatch to a WMMA/TensorOp-named implementation, rather than merely requesting FP16 through an API. It does not measure Tensor Core instruction counts or achieved utilization. The matrix-only kernel already loses to the coalesced integer distance kernel in this profile, and conversion adds a larger cost.

The FP32 grouped path was profiled separately rather than inheriting T2I's kernel assumption. It also selected the 128×128×8, four-stage SIMT grouped kernel, with grid `[168,1,1]`, block `[128,1,1]` and 255 registers/thread. Each actual matrix is M20,000 × N1 × K128. Under the verified naming convention, useful work occupies **0.777518%** of internal logical tile capacity, or 128.6144× capacity per useful slot. FP16's observed M16×N16×K128 tile has **6.25%** useful geometric capacity for N1. Both APIs have zero external matrix padding. These ratios remain geometry, not counter measurements or a claim that all padding slots execute identical work.

## Independent graph-stage controls

`stages_bucketed_1024.json` and `stages_grouped_fast_1024.json` capture matrix-only, selector-only, merge-only and full-core graphs on the actual first held-out B128/B1024 batches. Each has three repetitions and external timing nodes inside the graph. All final IDs/routes agree.

At B1024, grouped matrix-only spans 31.4–32.2 ms, selector-only 18.0–18.6 ms, merge about 0.78 ms, and full core 51.1–51.4 ms. Bucketed spans 33.3–34.0, 16.9–17.6, about 0.76, and 50.8–51.1 ms respectively. Isolated cache states differ, so these timings must not be added as a causal decomposition. The actual activity table above supplies the measured in-path kernel evidence.

## What this establishes

External padding, internal tile geometry, actual kernel duration and achieved hardware utilization are different quantities. This experiment measures the first three and has no counter evidence for the fourth. A genuine grouped API and TensorOp dispatch do not automatically improve useful ANNS throughput. The low-reuse N1 rerank case pays conversion and geometric slack; the shared full-list case obtains substantial reuse, but still pays matrix and selection costs.

This identifies an implementation regime and supplies strong matched evidence. It does not prove that all existing kernels cannot solve the remaining cost, that a new HBF controller is necessary, or that this is an OSDI contribution by itself.

## Evidence

- `activity_comparison.json` contains all measured phase sums and independent graph diagnostics.
- `observed_kernel_geometry.json` contains per-case arithmetic, launch metadata and observed/conditional labels.
- T2I JSONL, per-name summaries and endpoint checks are in `../t2i/activity_*`.
- BIGANN JSONL, exact keys, source hashes and summaries are in `../bigann-activity/`.
- Official generator source copies and hashes are in `cutlass-source/` and `activity-source-sha256.txt`.
- NCU remained unavailable due to counter permissions; nsys remained unavailable due to fixed `/tmp` ENOSPC. CUPTI uses only activity APIs and did not request additional privileges.
