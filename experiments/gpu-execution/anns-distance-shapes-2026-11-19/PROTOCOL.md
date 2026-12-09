# Real ANNS distance shape experiment — 2026-11-19

Status: measurement complete. See RESULTS.md and independent audits for numerical conclusions, invalid-run exclusions and the final matching INT8 confirmation. No HBF hardware or achieved DRAM/SM utilization is claimed.

Two distinct real cohorts, never combined into one end-to-end performance claim:

* BIGANN native GPU PQ candidate trace: 1,024 queries, 20,000 actual candidates/query, original uint8 D=128 vectors and record IDs. Exact L2 and ID tie-break, same candidate order. The original NVMe pipeline's historical timings are context, not measurements of this experiment.
* T2I10M GPU IVF coarse routing: 2,048 held-out queries, nprobe=256, D=200 FP32, unchanged IVF4096 memberships. Full-list scan is a separate search strategy, not a surrogate for PQ-filtered reranking. Save fresh GPU routes and all top-10 outputs.

Account separately for:

1. Shape padding: useful logical query-vector pairs versus API-requested padded pairs, including K padding when explicitly implemented.
2. Geometric tile occupancy: useful elements divided by launched logical tile capacity. This is not measured Tensor Core/SM utilization. Instruction/counter evidence is reported separately if available.
3. Extra pairs: comparisons outside each query's eligible set if using a batch candidate union. Such pairs must be masked from selection; their cost cannot be called useful work.
4. Reuse: exact candidate identity, distinct storage pages, and actual device memory traffic are different quantities. Membership-based reuse is an opportunity bound, not proof of reduced DRAM reads or latency.

Compare tuned coalesced dedicated distance plus hierarchical/fused top-k, explicit fused SIMT matrix tiles, shape-bucketed library GEMM, and true variable-shape grouped GEMM. For integer BIGANN inputs, include FP16 input/FP32 accumulation library GEMM if correctness is verified; do not silently relax precision for T2I. Tune on separate queries from confirmation; report the finite tested implementation family rather than assert a universal best kernel.

Save ordinary wall time, stage event spans, and preconstructed CUDA-graph GPU spans separately. Grouping, layout conversion, host/device metadata, score materialization, selection and returned IDs must be charged in the applicable service measurement. CUDA event spans include possible submission gaps; graph spans are not the sum of profiler kernel durations. No claim about service batch-wait latency without an arrival trace.

All performance execution is on an idle A6000 with a 32 GiB CuPy pool limit, one experiment at a time, TF32 disabled. End-point device allocations are recorded; this is not a continuous all-library peak-memory certificate. Remote system disk is full; new outputs/caches use the dedicated /dev/shm directory and are copied back to this workspace. Existing experiments remain unchanged.

HBF boundary: resident-input measurements remove preceding storage/link supply as a controlled experiment while retaining HBM reads. They expose the remaining GPU service cost but cannot measure an HBF bank/sense/controller or establish a physical HBF bottleneck. A bytes/service-time quotient is a representation-specific record consumption equivalent rate, not a measured crossover. Direct HBF loads, DMA/compute interference, candidate generation and arrival batching need their own evidence.
