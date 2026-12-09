# CUTLASS-level FP32 baselines and B2048 cost attribution

## Result

The final paired, same-quality resident-index endpoint is **66.742 ms for the strengthened cuBLAS baseline, 54.889 ms for CUTLASS plus separate top10, and 63.278 ms for the tuned CUTLASS fused epilogue**. Useful endpoint throughput is7.127,8.666 and7.517 TFLOP/s respectively. CUTLASS plus separate selection improves throughput about21.6% and latency about17.8% over this cuBLAS baseline. Fusion is implemented and improved substantially, but is not the winning implementation under the32 GiB budget.

This does **not** demonstrate a0.170->8.666 speedup for the same workload:0.170 referred to the earlier low-reuse final rerank. The present workload scans complete selected raw-vector IVF lists.

## Fixed contract and evidence

- All builds, experiments, ground-truth reuse, statistics and profiling ran remotely on cloudsys02 RTX A6000 GPU1. No local experiments or statistics.
- Unchanged original IVF4096 centroids/list membership, nprobe256,10M x200 FP32 base vectors, inner product. No PQ filtering in this full-list comparison. No index retraining, candidate pruning or recall relaxation.
- Same2048 content-deduplicated test queries and exact GPU FP32 ground truth from the previous experiment. Zero content overlap with historical train/validation/test arrays. Every tested final top10 set agrees with the reference. Recall@10=0.993798828125; good-query fraction at recall>=.9=0.990234375.
-32 GiB common GPU budget; the final main/control runs sampled at most15.43 GiB live allocations and at least31.32 GiB physical free memory on the approximately48 GiB device, safely below the budget. No competing GPU context was present during timings. Clocks were not locked.
- Ordinary warmed CPU-query->CPU-global-ID endpoint. Query copy, coarse routing, GPU membership grouping, metadata sizing/packing, allocation, GEMM, selection, merge and D2H are included. Offline index packing/installation, embedding generation, query arrivals and batch-formation delay are excluded. No precomputed grouping/graph replay is treated as free input.
- Main final multiwarp comparison uses5 rotated paired repetitions; the final resource-tuned comparison uses3. Additional branches are explicitly warmed before timing. The initial padded branch's first-use JIT-containing run is preserved as `results_padding_first_use.json` and excluded from conclusions.
- Shape selection uses these queries for timing calibration; this is a finite tested implementation family, not proof of a global optimum or an untouched performance holdout. Quality is verified on the entire2048-query population.

## What makes the baseline stronger

CUTLASS3.9.2, commit `ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e`, is used directly for the FP32 SIMT threadblock MMA, pipelined operand iterators and accumulator mapping. CUDA12.4 nvcc builds target sm_86. The main path uses FP32 FMA and disables TF32; it is not a renamed handwritten multiply loop.

Six threadblock/warp configurations were tested:32x128/16x64,64x128/32x64,128x128/32x64,64x256/32x64,32x128/16x32,64x128/16x64, all Ktile8. Grouped task scheduling and packing run on GPU. Irregular list/query sizes are passed as original dimensions, avoiding the old power-of-two query /512-column external padding.

The custom top10 epilogue uses CUTLASS's register-to-matrix mapping and streams16-row accumulator stripes through shared memory. It writes only local top10 pairs, not the full score matrix. A same-mainloop materialized-output control is retained. This is a CUTLASS-backed custom epilogue, not an official turnkey A6000 top-k primitive: [the official fused top-k example61 targets Hopper](https://github.com/NVIDIA/cutlass/blob/main/examples/61_hopper_gemm_with_topk_and_softmax/61_hopper_gemm_with_topk_and_softmax.cu).

The cuBLAS baseline was strengthened too. Local selection tiles128/256/512/1024 and one/four query warps per CTA were compared;1024 columns and four warps win this tested family. Its endpoint fell from~106 ms to~66 ms. The old106 ms baseline is **not** used to claim a CUTLASS gain. cuBLAS retains optimized interleaving of each bucket's GEMM and selection; a separate split-phase variant is diagnostic, because splitting changes cache/dispatch behavior.

For both paths, materialized selection is decoupled from GEMM tile width and uses1024 columns. Fused selection remains local to its GEMM tile; this creates more partial top10 outputs and more final-merge work. That is a concrete measured tradeoff of these implementations, not a theorem that fusion must lose.

## Final paired endpoint

`occupancy_control.json`,3 repetitions each, same queries and constraints:

| Implementation | Wall ms/B2048 | Useful endpoint TFLOP/s |
|---|---:|---:|
|cuBLAS, strengthened1024/four-warp selector|66.742|7.127|
|CUTLASS materialized, original resources|54.982|8.652|
|CUTLASS materialized, tuned resources|54.889|8.666|
|CUTLASS fused, tuned resources|63.278|7.517|

The independent5-repeat main comparison (`multiwarp_control.json`) gives66.426 ms cuBLAS and55.332 ms CUTLASS materialized. Its CUTLASS range53.460–59.650 ms includes grouping/preparation variation; the small difference between the two materialized resource settings is not a statistically established optimization.

## B2048 cost breakdown

Final tuned materialized path, stage intervals from actual endpoint execution:

| Stage | Mean ms | Interpretation |
|---|---:|---|
|Query copy + routing + result copy|1.102|Included in endpoint|
|GPU grouping/packing/preparation|1.557|Small after GPU grouping|
|GEMM, including materialized score writes|34.424|About13.82 useful TFLOP/s for this stage|
|Local top10|16.005|About29% of the endpoint|
|Final top10 merge|1.782|About3% of the endpoint|
|CPU wall total|54.889|Includes submission/allocation dependencies|

Stage event intervals and wall time differ slightly; do not treat isolated graph timing as the endpoint.

### External padding: measured paired removal

`results_final.json`, same CUTLASS configuration64x128, same1024-column selector:

| Input shape policy | GEMM ms | Endpoint ms | Materialized scores |
|---|---:|---:|---:|
|Power-of-two M and512-aligned N|48.866|68.961|7.664 GB|
|Original list/query sizes|33.822|54.216|4.757 GB|

Removing external padding saves~15.04 ms of GEMM-stage time and~14.75 ms of endpoint time in this pair. This includes changed arithmetic, score writes and edge behavior; it does not isolate floating-point instructions from memory traffic.

Logical work falls from766.406 to475.681 GFLOPs. **Tile-edge padding remains**: static SIMT FMA accounting gives617.398 GFLOPs for the original-size kernel, about29.8% above useful work, versus774.871 GFLOPs for the externally padded kernel. Thus removing61.1% extra logical work does not remove61.1% of actually issued tile work. Counts are derived from the launched full tiles, not hardware SASS instruction counters.

The measured padding savings and the cuBLAS->CUTLASS gain must not be added: they are overlapping counterfactual comparisons.

### GEMM execution efficiency and selection: separate evidence

The strongest split-phase cuBLAS diagnostic measures45.596 ms GEMM,17.870 ms local selection and1.724 ms merge, versus its68.031 ms endpoint. The optimized interleaved cuBLAS baseline is66.426 ms. The split diagnostic cannot be substituted as the baseline.

The unpadded CUTLASS GEMM stage is~34 ms, but the comparison with cuBLAS changes shape policy as well as kernel/scheduling. The same-CUTLASS padded/unpadded pair above is the causal padding control. The same-mainloop fused/unfused controls in `results_stream.json` isolate the fusion choice before the later selection-granularity and resource controls.

### Fused epilogue: real improvement, still not the endpoint winner

The untuned streamed CUTLASS fused endpoint is~79 ms. Profiling finds132 registers/thread and one resident256-thread CTA/SM. Constraining register allocation and setting the shared-memory carveout changes this to128 registers/thread, no compile-reported spills, and two CTAs/SM. Endpoint improves to63.278 ms. This control was required before interpreting the fusion gap.

The tuned fused GEMM+local-top10 stage still takes55.116 ms and final merge5.279 ms; the materialized path's GEMM+local top10 takes50.430 ms and merge1.782 ms. Avoiding4.757 GB of score materialization does not compensate for the slower combined execution and finer partial-result granularity. Live memory is lower for fusion, but memory capacity is not binding under the tested budget.

## Profiler evidence, not predicted speedups

Selected original-resource materialized CUTLASS64x128 kernel:

- DRAM385.22 GB/s; issue slots busy73.21%; occupancy24.92%;135 registers/thread.
- Reported FMA pipeline utilization53.2% includes FP32 and integer multiply/add operations; it is **not a direct FP32 TFLOP/s utilization measurement**.
- Pure measured stage useful throughput is~14 TFLOP/s, whereas counting tile-edge work gives~18 TFLOP/s. Neither is end-to-end throughput.

Final tuned fused CUTLASS64x256 kernel:

- Occupancy33.28%,128 registers/thread, two resident blocks/SM; shared-memory carveout102.4 KB/SM.
- Issue slots busy65.31%;34.68% cycles have no eligible warp. DRAM150.42 GB/s; FMA-pipeline metric38.3% with the same caveat.
- Compared with the untuned version, occupancy16.66%->33.28% and issue slots47.71%->65.31%, confirming the resource-threshold explanation. It still does not saturate DRAM or FP32 arithmetic alone.

Profiler replay runs at reported SM frequency1.41 GHz and changes kernel timing. Replay durations39.37/66.04 ms are diagnostic, not the ordinary endpoint stage times34.4/55.1 ms. Nsight's suggested speedup percentages are not treated as validated gains.

## How much remains after removing overhead?

Use the final54.889 ms materialized endpoint as the reference:

| Scenario | Useful endpoint TFLOP/s | Evidence status |
|---|---:|---|
|Current complete query endpoint|8.666|Measured, same quality|
|Same measured GEMM/preparation, local selection and merge made free|12.821|Conditional counterfactual only|
|Additionally scale GEMM time linearly to remove all remaining tile-edge work|16.290|Optimistic sensitivity estimate only|

The free-selection scenario subtracts measured16.005+1.782 ms while retaining GEMM and score writes. It does not produce valid top10 outputs by itself and is not an achieved implementation. The16.290 estimate additionally assumes GEMM time scales linearly with useful/tile work; changed occupancy, memory traffic and shape efficiency can invalidate that assumption. It is **not a universal hardware upper bound** and does not demonstrate that a zero-padding implementation exists.

What is verified is the external-padding removal and the~20–22% throughput improvement over the strongest tested compatible cuBLAS combination. Reaching38.7 useful end-to-end TFLOP/s is unsupported: that rated number is a pure FP32 arithmetic peak, while this endpoint still performs grouping, addressing, memory movement and top-k.

## Transfer-inclusive scope

The final paired full8 GB pinned-host index-refresh control gives397.021 ms cuBLAS,385.997 ms tuned CUTLASS materialized and393.093 ms tuned fusion. H2D alone is~331–332 ms. Compute-side gains therefore shrink to a few percent in this stress setup. It is not optimal demand paging, storage I/O or HBF measurement; the normal32 GiB-budget deployment can retain this index on GPU.

## Additional arithmetic mode and limits

An exploratory [CUTLASS3xTF32 mode](https://github.com/NVIDIA/cutlass/blob/main/examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm/27_ampere_3xtf32_fast_accurate_tensorop_gemm.cu) retained FP32 storage and passed the same top10/recall checks. Its data are in `results_tensor.json`. It uses Tensor Cores and different arithmetic, and was not carried through the final selector/resource tuning. It is excluded from the main matched-FP32-SIMT claim and cannot establish the best attainable Tensor Core performance. No Tensor Core work is counted as increased FP32 CUDA-core utilization.

The remaining evidence supports shape/edge waste, GEMM execution efficiency, and selection/epilogue scheduling as important costs. It does not establish an intrinsic ANNS lower bound or a new research mechanism after all possible strong implementations. The measured engineering gain is real; global optimality and novelty are unproven.

## Reproduction and provenance

Remote root `/home/kec23008/hbf-cutlass-2026-11-19`.
Interpreter `/home/kec23008/miniconda3/envs/gpu-anns/bin/python`; environment `CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8`.

Build the `.cu` sources remotely with `/usr/local/cuda/bin/nvcc -std=c++17 --expt-relaxed-constexpr -O3 -arch=sm_86 -Xcompiler -fPIC -shared -I/home/kec23008/third_party/cutlass-v3.9.2/include`, matching each `libcutlass_*.so` name in the scripts. Builds/logs preserve compiler resource reports.

Execution progression: `bench.py` (initial CUTLASS/full-tile epilogue), `selector_control.py`, `bench_stream.py` (streamed epilogue), `bench_final.py` (matched1024 materialized selection), `cublas_multiwarp.py` (final five-repeat strong baseline), `occupancy_control.py` (final resource tuning), and `final_summary.py`. The intermediate results document why the final baseline differs; they are not pooled as one experiment. `profile_cut.py` and `profile_occupancy.py` reproduce profiler captures.

Data are symlinked to the previous remote `test2048.npz`; raw vectors remain remote. Previous `run.py`, `kernels.cu`, and `blas.py` supply unchanged routing/grouping/merge/cuBLAS helpers. Source/binary/dependency hashes are recorded. Small results, result IDs, logs, profiler reports and source are copied locally for inspection. One-time JIT and build failures are retained with explicit names.
