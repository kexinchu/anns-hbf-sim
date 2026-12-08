# Existing-work screen and the 0.170-to-38.7 TFLOP/s objective

The 0.170 figure is useful FP32 inner-product throughput for BF16-stored final rerank candidates, not total GPU utilization or IVF producer throughput. The 38.7 figure is rated FP32 CUDA-core peak; Tensor Core execution uses a different applicable ceiling.

## Prior work boundaries

- [Faiss](https://arxiv.org/abs/1702.08734): optimized GPU selection and memory hierarchy; scalar distance + generic CuPy partition is not an established strongest baseline.
- [cuVS IVF-Flat](https://developer.nvidia.com/blog/accelerated-vector-search-approximating-with-nvidia-cuvs-ivf-flat/): optimized layout and fused distance/block-select-k. Coalescing and fusion are baseline engineering.
- [IVF-RaBitQ](https://arxiv.org/abs/2602.23999): GPU-native compressed-domain computation and fused search, potentially eliminating raw-vector rerank; useful-query throughput matters more than FP FLOP count.
- [RUMMY](https://www.usenix.org/system/files/nsdi24-zhang-zili-pipelining.pdf): cluster-centric reuse, balancing and reordered transfer/computation pipeline.
- [CABANA](https://experts.illinois.edu/en/publications/cabana-cluster-aware-query-batching-for-accelerating-billion-scal/): already reformulates cluster-shared GEMV into GEMM on AMX.
- [AMG artifact](https://zenodo.org/records/21523619): explicitly targets AMX/GPU IVF acceleration through GEMM reformulation and includes RUMMY+QG controls. Verified artifact description, not an A6000 reproduction or full paper audit; hardware recipe uses Granite Rapids/H100.

## New remote structural measurement

Same frozen T2I 1024 test queries, IVF4096/PQ40 index, nprobe256 and R1024 candidates. `reuse.py` reconstructs coarse routes with the unchanged index's CPU quantizer; these are not a trace of GPU-internal routing, and fine-boundary ties may differ. Final candidate reuse uses the actual frozen native GPU IDs.

| Batch | Final-candidate useful reuse | Full-list scan reuse | Scan work in lists targeted by ≥51 queries |
|---|---:|---:|---:|
|32|1.003845|2.484899|0%|
|128|1.016028|7.642972|0.024707%|
|1024|1.146371|59.127053|75.176962%|

Rerank batch128 has 131072 useful query-vector pairs but an average of 129005.5 distinct vectors. Computing every query against the union would expand distance work by 125.981934×. Reordering those same pairs does not create new useful reuse.

For BF16 payloads and FP32 arithmetic, let E be useful pairs and U distinct vectors. Ignoring query, output, metadata and conversion costs, and assuming every distinct payload must be read at least once from DRAM, useful arithmetic intensity is bounded by 2DE/(2DU)=E/U FLOP/B. At rated 768GB/s, the ideal useful throughput ceiling for batch128 is approximately 0.780 TFLOP/s, not 38.7. This is a conditional DRAM roof, not a universal bound for fully cache-resident workloads. Relative to measured0.170 it leaves roughly4.6× ideal headroom; not a promised speedup.

Reaching rated38.7 requires at least38.7/0.768=50.39 useful reuses under this simplified accounting; score materialization, metadata, finite tiles and other traffic raise requirements. This is necessary, not sufficient. Full-list rerouting has substantially more reuse than final rerank, especially at batch1024. Translating PQ list scans into raw-vector GEMM changes representation and traffic; the count alone cannot establish a speedup.

## New remote hardware reference

cloudsys02 GPU1, no competing context on that GPU; a separate task occupied GPU0. CuPy/cuBLAS float32 inputs/output, NVIDIA_TF32_OVERRIDE=0, five warmups,5 rounds×5 repetitions, CUDA events, all-one inputs and exact output check, no clock lock. Synthetic warm-resident GEMM; no ANN quality or service claim.

| M×N×K | FP32 TFLOP/s |
|---|---:|
|8192×8192×8192|26.422|
|128×1024×200|1.732|
|1024×2441×200|16.207|

Large dense matrices can reach tens of TFLOP/s on this card; the query-batch and short reduction dimension strongly limit smaller operations. These FP32 examples neither benchmark BF16 Tensor Cores nor establish best available kernels. They are structural controls, not performance predictions for ragged IVF groups.

## Remaining optimization scope

1. Final rerank: first compare coalesced/vector-cooperative distance plus optimized fused top-k to cuVS/Faiss refine. Expected target is a bandwidth/latency-efficient low-reuse kernel, not38.7. Count layout conversion and staging.
2. Dominant producer: compare GPU-native IVF-PQ and IVF-RaBitQ under matched memory and recall before treating the observed21.7ms as intrinsic. Profile real scan/selection/integer/memory operations.
3. Full-list shared work: evaluate cluster-grouped GEMM against CABANA/AMG-style grouping and RUMMY scheduling; charge query queue delay, ragged tile padding, representation expansion and selection. No novelty claim for grouping/fusion itself.
4. A research residual is not yet established. One possible test is whether a strict latency/memory budget leaves a measurable residual after the strongest compatible grouped, fused, quantized baseline. Report executed FLOPs, useful FLOPs, work amplification and query latency together. Drop a path that raises TFLOP/s by wasting work without improving matched-quality latency/QPS.

Local companions: `reuse.json`, `sgemm_reference.json`; scripts reproduce remotely. No local experiments or statistics were run.
