# A6000 ANNS launch and persistent-queue experiment

2026-11-19. All compilation, execution and result aggregation ran on cloudsys02, RTX A6000 GPU 1 (UUID GPU-474505f8-4b3d-0ba7-65de-8014425baee0). Local files are sources and copied evidence. No experiment ran locally.

## Finding

Persistent execution is feasible, but this real-rerank prototype did not beat ordinary native CUDA launches or CUDA Graph. The current large-batch full-list workload also has little launch-only headroom. These observations do not rule out persistent scheduling for a different, dynamically dependent ANN workload.

## Full-list B=2048 trace

Instrumented the existing CUTLASS materialized-GEMM + separate top-k endpoint, retaining IVF4096/PQ40 membership, nprobe=256, D=200 and the fresh 2048-query test set. Three repeated calls after warmup. Nsight Systems CUDA-profiler-API capture; raw trace in full_scan.nsys-rep, aggregation in trace_summary.json.

- 165 kernels total, 55 per call.
- Outer range 171.470034 ms; union of GPU kernel/copy/memset activity 163.988126 ms.
- All uncovered time 7.481908 ms, or 2.494 ms/call and 4.36% of range.
- GEMM 35.156 ms/call; local selection 15.901 ms/call; merge approximately 1.752 ms/call.
- Removing every uncovered interval, with GPU work unchanged, yields only about 1.046x speedup of this traced range. This is an optimistic launch-only ceiling, not a measured optimization.

The outer range also contains post-timing FLOP accounting and Python bookkeeping. Uncovered time includes synchronization and preparation, not just launch latency. CPU API durations overlap device work and must not be added to GPU durations. Profiling timings are not substituted for previous unprofiled endpoint timings. This workload is GPU-resident; no physical HBF latency was measured.

## Real frozen-candidate rerank

1024 real test queries, 1024 identical frozen IVF candidates/query, D=200, BF16 candidate storage, FP32 accumulation, exact top-10 selection for those scores. These are the earlier rerank test queries, distinct from the fresh B2048 full-list population. All variants returned identical top-10 sets; recall@10=0.95703125.

Timing starts before copying each query into pinned host staging and ends when result IDs are available to the CPU. Includes query transport, submission, scoring, selection, result transport and completion wait. Candidate generation and raw-vector fetch are excluded; candidate payloads are already GPU resident. Five rotated-order rounds, eight warm requests per configuration per round. Closed-loop requests, no arrival-queue latency. Graph construction and persistent-worker startup amortized separately; startup samples are retained. No Python dispatch occurs inside the timed request loop.

| Batch | Native launches, us | CUDA Graph, us | Best tested persistent, us |
|---|---:|---:|---:|
| 1 | 32.736 | 29.440 | 34.233 (83 workers) |
| 32 | 57.624 | 64.856 | 99.817 (167 workers) |
| 128 | 141.807 | 138.834 | 299.989 (167 workers) |

Means across five rounds; persistent worker counts tested: 21, 83, 167. Selecting the best observed worker count favors the prototype. B128 has 40 measured batches overall; this is not a p99 study. Ordinary versus Graph small differences are not consistently positive across batches/runs, so no universal Graph speedup claim follows.

Native and Graph share exactly the same dot and CUB radix-sort device functions as persistent execution. Persistent has a host request/completion mailbox, GPU dispatcher and device work queue. It remains alive across requests, and receives changing query data and descriptors without a kernel launch per request. No GPUOS operator injection implementation or GPUOS artifact reproduction is claimed.

The initial queue gave every eight-candidate tile its own published task and atomic claim. Caching device metadata and limiting system fences did not fix its approximately 10.185 ms B128 time (167 workers, queue_results_v2.json). The final variant claims eight tiles at once and performs selection inline in the last finishing tile's CTA. B128 fell to approximately 0.300 ms, about 34x faster than that prototype, but still 2.16x slower than Graph. This intervention changes both task claiming and selection dispatch; it does not isolate one atomic instruction as the cause.

Persistent uses GPU reads/writes of mapped pinned host input/output; ordinary/Graph use asynchronous DMA copies. These transports and retained resources differ. The comparison measures the implementations' scoped service latency, not a pure launch-cost subtraction. Scratch includes a common allocated queue State, with the old ring arrays retained even in the batched version. Worker occupancy is checked before launch. Resident resource retention, remaining per-tile fences, polling and transport still need independent attribution before diagnosing the remaining gap. The prototype is closed-loop and not a production concurrent server.

## Implication

The relevant condition is removable launch/dependency idle time exceeding queue management, synchronization, resource-retention and transport costs. Small operators alone do not establish this condition. Current evidence favors retaining optimized large GEMM/top-k kernels and native/Graph submission for this workload.

A further persistent-runtime claim needs a real dynamic ANN trace where the strongest fused/Graph baseline retains significant CPU-mediated dependency gaps. Compare at identical candidates, recall, memory and arrival load, including candidate generation/fetch, queueing, transfer and result completion. GPU-generated ready work and cross-query scheduling could be tested there; persistence and a task queue themselves are already prior art. No whole-ANNS throughput gain or HBF bottleneck reversal is demonstrated here.

Reference: GPUOS, https://arxiv.org/html/2604.17861v1 . Sources queue.cu (final), queue_v2.cu, bench_queue.py and trace.py; remote final source is named queue_v3.cu, with remote binary/source hashes in SHA256SUMS. All GPU processes had exited at final nvidia-smi verification.
