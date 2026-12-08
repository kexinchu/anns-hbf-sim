# Real dynamic CAGRA: no qualifying host dependency handoff found

2026-11-19. All index construction, compilation, GPU execution, ground-truth generation and statistical analysis ran on cloudsys02, A6000 GPU1. Local work was source/document editing and evidence backup only. No persistent runtime or traversal modification was implemented.

## Decision

The tested native CAGRA already performs result-dependent frontier selection, distance evaluation and termination on the GPU. CUDA Graph plus ordinary cross-query concurrency leaves no demonstrated CPU-mediated search-to-selection dependency to replace. Do not promote a persistent runtime from this experiment. This is a negative result for this workload and proposed handoff, not proof that all dynamic ANNS or HBF deployments lack such dependencies.

## Fixed workload and controls

- cuVS 26.02.00 CAGRA, complete Text2Image10M: 10,000,000 FP32 vectors, D=200, inner product. Graph degree64, intermediate degree128, NN-descent20. Build once; every execution mode references the identical raw graph and vector matrix. This is a new CAGRA index relative to earlier IVF experiments, not an IVF/CAGRA speed comparison.
- Validation: 1024 queries. Native SINGLE_CTA, MULTI_CTA and AUTO, B=1/32, itopk64/128/256/512 and widths1/2 were screened. The final controls all use MULTI_CTA, itopk256, width1, persistent=false.
- Initial B32 itop128 passed validation marginally but failed preliminary test recall (0.949219). Its timing is excluded and retained in `evidence/invalid_marginal_recall/`. After freezing the common stronger parameters, a fresh 2048-query confirmation cohort was selected from source positions30000 onward, content-deduplicated against all prior train/validation/test cohorts and itself. Exact FP32 GPU flat-IP top10 was recomputed against the same10M base. See `evidence/confirmation_manifest.json` for IDs/hash.
- Final72 runs: eight execution configurations × three identical arrival schedules × three rotated repetitions. Quality gate: mean recall@10>=0.95 and fraction of queries with recall@10>=0.9 at least0.90. All72 passed: mean recall0.979102–0.981006; minimum passing-query fraction0.961426.
- Query inputs and returned IDs cross PCIe using pinned host buffers. Endpoint includes staging, query H2D, complete real traversal, final selection, ID D2H and host completion observation. Per-query latency begins at its scheduled arrival; batch formation and queueing are charged. Server makespan also includes copying returned IDs into the result array. Per-query completion timestamp precedes that small bookkeeping copy. Offline build, resident-index load, Graph capture and warmup are excluded: these are warm-service endpoints, not cold-start measurements.
- Same32GiB device-memory budget, residency and FP32 representation; logged post-run device usage10,959,519,744–11,230,052,352 bytes. CUDA Graph and concurrency use extra workspace inside that budget. These are recorded post-run usage checks, not a continuous allocator peak audit; do not call them exact peak-memory measurements.
- Native multi-CTA has small nondeterminism: repeat answer-set identity about98.2–99.6%, and native/Graph identity about98.2–99.7%. No claim of bit-identical outputs; quality, index and search parameters are matched. See `evidence/answer_comparison.json`.

## Unprofiled end-to-end measurements

Median across three repetitions, all2048 confirmation queries. These are actual A6000 warm-service measurements, not HBF latency modeling.

At one query per100us (10k offered QPS):

| Execution | p50 latency (us) | p99 latency (us) |
|---|---:|---:|
| Native fused traversal, B1, serial | 204250 | 404435 |
| Graph, B1, serial | 195814 | 387859 |
| Native, B1, up to8 in flight | 298.7 | 326.3 |
| Graph, B1, up to8 in flight | 288.4 | 310.1 |
| Native, B32, up to2 batches | 2230.3 | 3781.3 |
| Graph, B32, up to2 batches | 2226.3 | 3780.1 |

Serial overload causes queueing. Ordinary asynchronous queries remove it. Adding Graph to asynchronous B1 reduces p50 about3.4% and p99 about5.0%; this is existing baseline capability, not a new mechanism. B32 has high throughput but pays batch formation at this arrival rate.

All2048 queries ready at time zero:

| Execution | QPS |
|---|---:|
| Native B1, serial | 3335 |
| Graph B1, serial | 3433 |
| Native B1,8 in flight | 23548 |
| Graph B1,8 in flight | 25611 |
| Native B32,2 batches in flight | 50892 |
| Graph B32,2 batches in flight | 51015 |

Graph adds only0.24% over the tested asynchronous B32 baseline, insufficient evidence of a meaningful gain with three repeats. This is a bounded control matrix, not an exhaustive optimum over batch sizes and concurrency. At2k offered QPS, B1 async+Graph p50/p99 are289.2/314.3us; B32 waits for batch formation and reaches about8.43/16.18ms.

## Actual dependency evidence

Nsight Systems2025.6.3 captured complete2048-query searches for native B1 serial, B1 async+Graph at10k offered QPS, and saturated B32 async+Graph. CUDA API correlation IDs join NVTX submission/completion ranges to H2D, four actual GPU kernels and D2H. `traces/timeline_*.csv` and `traces/dependency_*.json` preserve per-request timestamps and each search-to-top-k witness. B32 rows represent64 batches of32 queries.

The sequence is query H2D → initialization → dynamic search → final top-k → distance sign mapping → result-ID D2H. The release-matched `v26.02.00` source, `source_multi_cta_v26.02.00.cuh` lines267–334, contains the real loop: select next parent from current results, test termination, fetch its neighbors, evaluate distances. It is not a replay of frozen candidates. Source: https://github.com/rapidsai/cuvs/blob/v26.02.00/cpp/src/neighbors/detail/cagra/search_multi_cta_kernel-inl.cuh . The release source corroborates the installed version; it is not a bit-for-bit binary provenance audit.

For B1 async+Graph:

- Search kernel median263.7us; final top-k8.0us. These are instrumented kernel times, not FLOPS or a compute-versus-memory diagnosis.
- Search→top-k successor was already submitted before search completion for2048/2048 queries. Its positive uncovered gap has median0us and p99 0us. Nsight reports tiny same-stream timestamp overlaps; negative intervals are clamped to zero. This means no resolved gap, not physically zero scheduling cost.
- Initialization→search gap median0.064us. H2D→initialization median5.504us and last-kernel→D2H median4.448us remain; they are copy/compute transitions, not result-dependent CPU decisions. Resource readiness is not proven merely by observing these gaps.
- GPU activity union covers98.78% of the traced wall interval. This does not measure SM utilization and is not a request-latency savings bound.

Concrete counterexample to attributing a large dependent gap to CPU handoff: in B32 async+Graph, the batch beginning at query800 ends its search at47,049,506ns and starts final top-k at47,555,428ns: a505.922us gap. Its Graph launch had already returned at46,241,118ns, before the predecessor finished. Other queries' GPU work covers the entire505.922us interval. Across all64 batches, search→top-k gaps total8,864,836ns and overlapping work covers8,864,612ns (>99.997%). Thus these are device-side scheduling/resource-wait candidates, not evidence for removing a late host submission. Their sum is not removable endpoint latency. Establishing the precise SM/resource cause would require further kernel-level profiling.

The final confirmation does not log candidate IDs or iteration-internal timestamps from inside the fused kernel; doing that would require a separate instrumented build and perturbation check. It establishes the absence of a host round trip at the tested dependent kernel boundary, rather than a complete instruction-level DAG of traversal.

## Instrumentation limits and falsification outcome

Profiler runs are used for causal ordering only. Native service p50 rises from296.7us unprofiled to316.2us profiled. Async+Graph request p50/p99 rises from288.4/310.1us to303.1/2257.8us, including capture-start effects and tracing perturbation. Do not use the profiled notification tail as a runtime opportunity or quote it as production p99. Batched trace makespan41.13ms versus unprofiled about40.14ms also reflects overhead. No latency improvement is derived from summing traced gaps.

No handoff met the promotion gate, so no new handoff/persistent implementation was tested or claimed. The next justified optimization target within this implementation is kernel work or device-side scheduling, with separate evidence needed to distinguish irregular memory access, selection, synchronization and arithmetic. This experiment alone does not establish a compute bottleneck or a route to dense-GEMM peak TFLOPS.

HBF is absent: the complete graph/vectors reside in GPU memory. No HBF bandwidth, sense saving, external-vector fetch or HBF end-to-end benefit is measured. A future HBF claim needs a real data-dependent external-fetch path and its own matched asynchronous baseline; do not append a modeled HBF interval to these traces and call it a measured counterexample.

## Reproducibility and failures retained

Remote working directory: `/home/kec23008/hbf-dynamic-cagra-2026-11-19`. Python/compiler environment: `/home/kec23008/miniconda3/envs/gpu-anns`. Driver built with nvcc C++17, O3, sm86, `RAFT_SYSTEM_LITTLE_ENDIAN=1`, `LIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE`, extended lambdas, relaxed constexpr; linked cuVS/RAFT/RMM/CUDA runtime. GPU selected with `CUDA_VISIBLE_DEVICES=1`.

`driver suite` produces the72 unprofiled runs; `summarize.py` computes their statistics remotely. Trace commands use `driver trace 1 1 256 1 1 0 100 profile_native`, `driver trace 1 1 256 1 8 1 100 profile_async_graph`, and `driver trace 1 32 256 1 2 1 0 profile_batch_graph`, under nsys CUDA+NVTX node-level Graph tracing and cudaProfilerApi capture. `timeline.py` analyzes their SQLite exports on the server.

The first native driver failed because its RAFT resources outlived the CUDA stream; this was fixed before accepted runs. Old Nsight2023.4.4 could collect but failed import with an event-order error; that log/raw remote artifact is retained. A newer official package was unpacked in `/dev/shm/kec23008-hbf-nsys`, without changing system packages. The shared system disk filled during analysis; subsequent SQLite temporary storage and outputs used remote RAM. Local `traces/*.nsys-rep` are backups of the three successful complete captures and can regenerate SQLite exports. No other tasks' data was removed. GPU1 was idle and released at final verification.
