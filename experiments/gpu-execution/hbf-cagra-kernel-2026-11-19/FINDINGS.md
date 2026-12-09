# CAGRA kernel and concurrent selection: a real resource conflict, about2% endpoint gain

2026-11-19. All compilation, GPU execution, exact-candidate validation, profiling and statistical analysis ran on cloudsys02 A6000 GPU1. Local files are source edits and backups of remote evidence. GPU0 was untouched. Final GPU1 verification showed71MiB and0% utilization after the experiments exited.

## Main result

The original505.922us search→top-k wait has a concrete resource-admission explanation: final top-k requires an entire SM register file, while another batch's search CTAs occupy the SMs. A resource-light exact selector removes the measured positive dependency gaps and improves saturated B32/two-batch Graph+async throughput by2.01%. It does not remove a comparable amount of server idle time: the original wait overlapped useful search. The dominant search work remains bandwidth-bound in the sampled B32 case, not FP32-compute-bound.

This is a bounded implementation improvement, not evidence for a persistent runtime or a novel general selection algorithm. No changes were made to the CAGRA graph, vector representation, traversal kernel, search parameters, candidate generation, or distance computation.

## Frozen controls and evidence

Reuse the exact previous10M×200 FP32 inner-product CAGRA graph and2048-query independent confirmation cohort. MULTI_CTA, itopk256, width1, top10, persistent=false. The current experiment introduces no parameter tuning against query labels. Each paired comparison has the same batch size, concurrency, arrivals, Graph execution and32GiB budget. B1 uses8 slots; B32 uses1 or2 slots. Arrival gaps0/100/500us; five alternating-order repetitions:90 accepted runs.

All90 runs pass the same quality gates: mean recall@10>=.95 and fraction with per-query recall>=.9 at least.90. Observed mean recall range .979395–.981152; minimum passing-query fraction .960449. Native traversal has existing nondeterminism, so separate runs need not have bit-identical candidate sets. Within each execution, the selector consumes precisely the native traversal's actual intermediate scores/IDs.

The timed path includes input staging, H2D, real dynamic search, selection, ID D2H, completion observation and queueing. Offline index build/load, Graph construction and warmup are excluded. Per-query completion precedes the result-array bookkeeping copy; server makespan includes it, consistent with the prior driver. No validation snapshots run in timed experiments.

Device usage logged at11,223,760,896 bytes in the paired suite; RMM reserved high-water32MiB, Graph reserved high-water256MiB. Fixed graph+vectors total10.56GB. High-water checks and observed device usage remain well below32GiB. The optimization retains the original workspace rather than gaining capacity from a smaller index. These counters are stronger than the previous post-run-only checks, but are not a complete independent accounting of every CUDA driver's internal allocation.

Raw endpoints and per-query answers: `evidence/paired_*.csv`, `evidence/paired_*.u32`. Summary: `evidence/paired_summary.json`. Hashes: `evidence/SHA256SUMS`.

## What the search kernel actually spends resources on

Nsight Compute2024.1.1 full reports are from one representative native warmup invocation per shape, using the same first query/batch of the confirmation cohort. Kernel replay and default profiling cache/clock behavior isolate the kernel and serialize counter collection; they do not measure concurrent service latency. Do not generalize these single-invocation counters to every query, or subtract them from unprofiled endpoints.

| Counter / observation | B1 search | B32 search |
|---|---:|---:|
| Search grid | 8 CTAs ×1024 threads | 256 CTAs ×256 threads |
| DRAM throughput | 33.44GB/s,4.59% | 634.62GB/s,87.07% |
| Executed FP32 arithmetic throughput | 0.0228TFLOP/s | 0.3721TFLOP/s |
| CTA-barrier stall share of average warp cycles between issued instructions | 65.4% | 43.3% |
| Profiled isolated kernel duration | 358.69us | 677.54us |

FP32 values are derived remotely from predicated thread FFMA/FADD/FMUL counters: `(2*FFMA+FADD+FMUL) per elapsed cycle × measured SM GHz /1000`. They count executed arithmetic, not only useful distances, and are not endpoint TFLOPS. See `evidence/fp32_tflops.json`, raw counter CSVs and units in `counter_summary.json`.

- **Irregular memory access:** B32 reads427.48MB and writes2.50MB in the sampled search. L1/TEX and L2 hit rates are3.46% and3.62%; most accesses reach DRAM. Vector-sector utilization is nevertheless about30.5/32 bytes: graph-selected addresses are scattered, but intra-vector coalescing is already fairly good. The main large-batch pressure is actual DRAM traffic, not a demonstrated gross coalescing defect. The counter report's local improvement estimates are not measured gains.
- **Arithmetic:** B32 compute/SM throughput is28.25%, but executed FP32 is only about0.37TFLOP/s. Those metrics are different; ALU/integer operations and address/hash/control work account for part of non-FP32 activity. Math-pipeline throttle is only0.162 cycles per issue versus20.22 total average warp cycles between issued instructions. There is no evidence of saturation of FP32 execution capacity.
- **Synchronization and selection inside traversal:** B32 barrier stalls8.762 cycles per issue, long scoreboard4.945, short scoreboard1.419, against20.22 total. B1 barrier stalls24.046 against about36.7 total, and its8-CTA grid cannot occupy84 SMs. Release source shows a single warp doing iterative top-k/parent selection followed by CTA barriers, alongside distance/hash work. This explains potential imbalance but does not identify every stall's originating stage.
- **Final selection:** The separate native final top-k takes10.21us in isolated NCU replay, but a traced concurrent execution can wait hundreds of microseconds before admission and can run more slowly while competing for device resources.

These are overlapping pipeline/stall observations, **not four additive wall-time percentages**. A barrier may amplify a preceding memory stall or single-warp selection; long scoreboard may include several memory instructions. No source-instrumented per-iteration timer decomposition was performed, so the exact internal selection-versus-distance wall-time split remains unresolved. The measured result is stronger than a “GPU busy” observation, but does not prove that all search work is purely DRAM service.

## The505.922us witness

Original trace: `../hbf-dynamic-cagra-2026-11-19/traces/batch_graph.nsys-rep`.

- Batch beginning at query800 ends its search at47,049,506ns; its final top-k starts at47,555,428ns.
- Its Graph launch returned at46,241,118ns: the successor was already issued before the predecessor finished.
- Query832's search runs on the other stream from46,971,714ns to47,610,853ns, covering the entire505.922us wait.
- That competing search launches8×32 CTAs,256 threads per CTA,62 registers/thread,3912B dynamic shared memory. Its register occupancy limit is4 CTAs/SM.
- Native final top-k launches32 CTAs, each1024 threads and64 registers/thread:65,536 registers per CTA, plus21,344B static shared memory. It cannot co-reside with any nonempty search CTA on that SM. It needs an SM to drain, rather than merely a spare warp or a timely host submission.

The resource exclusion follows from the launch footprint. Whole-kernel timelines do not show per-SM CTA residency, so they cannot assign every nanosecond of this particular interval uniquely between register admission, scheduling policy and distributed CTA completion. The local intervention below provides additional causal evidence for resource incompatibility; it is not a per-cycle SM reconstruction.

## Minimal intervention and correctness

Only replace the final Graph kernel node for exact top10 of256 FP32 intermediate candidates. The fixed cuVS26.02 ABI/shape is checked before replacement; exactly one final-selector node must match. The native search, its8 CTAs/query, outputs, Graph dependencies, distance sign-mapping and copies remain intact.

The replacement uses128 threads and repeated warp/block minimum reductions over the256 scores. It preserves ascending-score selection and duplicate occurrences; ties may choose a different equal-score candidate. It writes the same10 score/ID slots. No new memory is allocated in the timed device path. This is deliberately a shape-specific exact selector, not a general-purpose top-k library.

| Resource / isolated measurement | Native final top-k | Replacement |
|---|---:|---:|
| Threads/CTA | 1024 | 128 |
| Registers/thread | 64 | 22 |
| Raw registers/CTA before allocation rounding | 65536 | 2816 |
| Static shared memory | 21344B | 36B |
| Isolated NCU duration | 10.21us | 9.25us |

The isolated speed difference is small. The much lower footprint allows the replacement to share an SM with ongoing search CTAs.

Correctness validation snapshots actual intermediate scores/IDs with a diagnostic Graph kernel before scratch lifetime ends, then checks every returned score rank and candidate multiplicity against a CPU exact sort on the remote server. All2048 queries pass for B32/two-slot and B1/eight-slot runs. Snapshot/copy/CPU-check overhead is absent from performance runs. See `verify_small_v3.log` and `verify_small_b1.log`. Original native kernels use1024 threads intentionally; their block dimension was not changed in place, and no undocumented assumption about their smaller-block correctness was used.

## Does the wait disappear?

Fresh baseline and optimized Nsight Systems2025.6.3 captures use the same current driver build, queries, parameters and B32/two-batch Graph+async setting. These timing values are instrumented diagnostics, not production latency estimates.

| Dependency / execution metric | Fresh native baseline | Replacement |
|---|---:|---:|
| Search→selection positive gap p50 | 97.344us | 0us |
| Gap p99 | 524.013us | 0us |
| Selection execution p50 under concurrency | 42.0us | 15.248us |
| Selection execution p99 | 224.209us | 18.514us |
| Selectors overlapping another batch's search | 79.7% | 98.4% |

The original trace's p50/p99 gaps were44.112/488.826us, demonstrating scheduling variation across captures. In the optimized capture, no positive gap is resolved; small negative CUPTI timestamp differences are clamped to zero. This is not a claim of zero physical launch latency. All64 batched selections are included. Raw pairs and resource attributes are in `trace_comparison.json`.

## Net end-to-end benefit against Graph+async

Five repetitions, alternating baseline/replacement order, all2048 requests. Table gives medians across repetitions. Both sides already use Graph and ordinary asynchronous queries.

| Workload | Native baseline | Replacement | Interpretation |
|---|---:|---:|---|
| B32,2 concurrent batches, all requests ready: makespan | 40.2178ms | 39.4239ms | about1.97% lower |
| Same: throughput | 50922.7QPS | 51948.2QPS | **2.01% higher** |
| Same: p50 request latency | 20.8425ms | 20.3451ms | about2.39% lower, includes queueing |
| Same: p99 request latency | 40.2175ms | 39.4237ms | about1.97% lower |
| B32,one batch, all requests ready: makespan | 43.3025ms | 43.2543ms | negligible difference |
| B1,8 slots,10k offered QPS: p50 | 291.080us | 284.873us | about2.13% lower |
| Same: p99 | 311.129us | 310.312us | about0.26% lower |

For saturated B32/two-batch, paired makespan reductions in the five rounds are1.979%,1.976%,1.922%,1.826%,2.189%: a small but consistent observed gain. Single-batch paired reductions are only0.029%–0.224%, supporting the concurrency/resource explanation rather than a large isolated algorithm speedup.

B32 at10k or2k offered QPS has no material server-throughput benefit; arrivals/formation dominate. B1 at2k offered QPS shows mixed-sign latency changes, so no stable gain is claimed there. B1 saturation includes a large first-repetition baseline outlier; all data are retained, and no20% improvement claim is made from it. Five repetitions do not establish a broad production SLO guarantee.

Why only2% after eliminating hundreds of microseconds of request-level waiting? The wait was covered by another batch's useful search, so it was largely a dependency/resource ordering cost, not idle GPU capacity. Eliminating it advances final selection and retirement, but displaces/competes with some existing device work, and leaves the approximately bandwidth-saturated search untouched. The disappearance of a wait and the endpoint gain are distinct measurements.

## Decision and remaining boundary

Retain the small selector as a measured shape-specific engineering improvement. It is the largest concretely isolated removable admission wait examined here, not a proven global maximum over all possible search optimizations. It does not justify a new persistent runtime, a38.7TFLOP/s target for this memory-heavy traversal, or an OSDI novelty claim based on combining known techniques.

The main remaining B32 issue is search traffic and irregular traversal work; B1 has sparse parallelism and CTA synchronization/imbalance. Separating the kernel's internal selection and distance phases more exactly requires an instrumented source build with perturbation controls, not converting warp-stall percentages into elapsed-time savings. No HBF device or external-vector fetch is involved in these GPU-resident experiments, so no HBF bottleneck transition or end-to-end HBF benefit is established.

## Reproduction and preserved failures

Persistent remote artifacts: `/home/kec23008/hbf-cagra-kernel-2026-11-19`; original execution directory `/dev/shm/kec23008-cagra-kernel`. CUDA_VISIBLE_DEVICES=1; compiler/Python environment `/home/kec23008/miniconda3/envs/gpu-anns`.

Compile `driver.cu` with nvcc `-std=c++17 -O3 -lineinfo -arch=sm_86 -DRAFT_SYSTEM_LITTLE_ENDIAN=1 -DLIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE --extended-lambda --expt-relaxed-constexpr`, environment include/include/rapids and lib paths, linking cuvs,raft,rmm,cudart,dl. Accepted binary is `driver_v4`. `driver_v4 paired` runs the90 comparisons; `analyze.py` computes summaries remotely. `SMALL_TOPK=1 CHECK_SELECTOR=1 driver_v4 trace 1 1 256 1 8 1 100 verify_small_b1` is the diagnostic B1 correctness run; B32 uses `1 32 256 1 2 1 0`.

Nsight Compute uses full sections, demangled kernel matching, launch-count1; separate native search B1/B32, native final top-k and replacement reports are retained. Nsight Systems uses CUDA+NVTX, node-level Graph tracing and cudaProfilerApi capture. `compare_traces.py` joins Graph correlation IDs and calculates positive search-to-selection gaps and concurrent search overlap.

Failures are retained: initial NCU filter matched no kernels until demangled-name matching was enabled; selector compilation needed an explicit infinity bit pattern; direct diagnostic Graph memcpy of graph-allocated scratch failed, so validation switched to a device snapshot before release; the initial Graph-node matcher rejected B1's1024-thread search node and was corrected to distinguish its nonzero dynamic shared-memory requirement. None of these failed runs contributes accepted timing. Small-shape ABI checks remain explicit, and this prototype is not portable across arbitrary cuVS versions or candidate counts without integration and retesting.
