# Independent final IVF evidence audit

**Saved-artifact checks passed for the eight formal conditions and three profiler cases.** These are 128-query conditional closed-loop pilots, not the full 4096-query/budget matrix and not measured HBF end-to-end throughput. No GPU jobs were launched by this review.

Reproducible checks: `review_evidence.py` → `REVIEW.json`, `review-command.log`; `review_traces.py` → `REVIEW_TRACES.json`, `review-traces-command.log`. Inputs are opened read-only; scripts only write review artifacts.

## What was independently verified

- For every saved query and repetition: answer/candidate shape and ID range, unique top-10, finite and nondecreasing final distances, final IDs contained in candidates, saved answer hash, recall recomputed against the hash-matched GT-v3, and complete-window counts.
- All A/B/C formal configurations have 128 **distinct** queries and three timing repetitions; C-fixed has 128 distinct queries and one repetition. Repetitions are not extra quality samples. L3 and P3 produce identical candidate and final-ID arrays for each corresponding query/repetition.
- All loaded-source copies match their recorded hashes. Every formal/profile case uses the same engine (`d910120a...`), runner (`374b1dae...`), CUDA kernels (`af556889...`), and model (`674e1270...`). Local source copies and GT were independently hashed. Larger remote index/data hashes are recorded provenance; this review does not claim to have rehashed absent multi-GB artifacts locally.
- Every window obeys the exact integer-clock identity: counted CUDA event stage durations, rounded per stage to ps, plus `sum(read.complete - read.submit)` equals its conditional completion duration. No functional H2D/D2H bridge cost is silently added to that model clock. Read known/admission/submission/completion order is valid; per-read destination is <=64 MiB; delivery counters reconcile. Shared link input is exactly `3e12 B/s`; calibration/performance-ready flags remain false.
- Every saved memory ledger includes actual CuPy reserved bytes, cache descriptor metadata, resident host-directory charge and 64 MiB receiver; all fit 8 GiB. Recorded HBF representation fits the declared storage budget. Native cuVS is absent from these custom runners, so their CuPy pool cap is the relevant allocator limit.
- All eight saved first-window full traces were streamed and independently checked barrier by barrier for request accounting, service intervals, receiver capacity, visibility/release and delivery bytes. Detailed trace coverage is **rep0, query window 4608:4640**, not every query/repetition. See `REVIEW_TRACES.json` for exact event/request counts.
- Main/profile isolation wrappers exited successfully. Their 799/69 GPU samples respectively show at most one compute context. These are finite samples and do not prove the absence of intersample activity.

## Quality, timing and resource scope

Means below are **per ready32 window**, averaged over the saved P3 repetitions/windows. CUDA event envelopes are not pure GPU kernel service, and conditional clocks are not harness wall time.

| Organization | Recall on 128 distinct queries | CUDA-event stages | P3 read-completion path | Maximum logical budget |
|---|---:|---:|---:|---:|
| A | .96953125 | 397.950 ms | 1.113 ms | 1.997 GiB |
| B | .98046875 | 574.809 ms | 1.033 ms | 2.372 GiB |
| C-adaptive | .98046875 | 1100.182 ms | 1.284 ms | 2.044 GiB |
| C-fixed control | .98750000 | 479.110 ms | 1.103 ms | 2.116 GiB |

These meet the chosen mean-recall pilot gate; they are not exactly recall-matched points. A's ordinary query-level normal 95% interval has lower endpoint about .94990, so 128 queries do not certify its population recall exceeds .96. This is an uncertainty statement, not a retroactive change to the mean gate. The planned larger quality evaluation remains necessary.

L3/P3 calls independently sample GPU timing, so their total-clock difference is not an isolated causal estimate of bank/sense cost. Compare their explicitly recorded read-completion paths, or hold measured compute costs fixed for a model-only counterfactual. Read-completion path means sense/Core/link/local write/queueing together, not pure media service.

## Cache lifecycle and interpretation

The frozen source uses actual received GPU tile views as code/ID cache entries; B also retains received centroid GPU views. Data are fetched from backing only after the corresponding model barrier. Cache hits address those retained GPU buffers. The source does not merely deduct bytes while rereading backing for free. Cache descriptors are budgeted, and CuPy reserved storage includes whole retained tiles and alignment overhead.

Warmup uses training queries 0:32 in FUNCTIONAL mode with profiler disabled. `begin_rep()` subsequently clears code/centroid caches and creates a new model; within each repetition, cached payload and bank state survive between windows. First-window cache sizes and delivery counts reset consistently across repetitions. C can have nonzero cache hits even in its first window because adaptive waves revisit lists within that same initially cold window.

Later windows are **partially warmed by earlier evaluation queries**, not a separate training-prewarmed cache experiment or guaranteed steady state. A ends with 3667/4096 cached lists; C ends with 3831/4096. B reaches all 4096 in its first window. Different windows contain different queries: cold-versus-later recall/timing differences are not paired estimates of cache benefit. Cross-window raw-vector caching is absent, and raw rerank is sequential by query; therefore the strongest compatible ordinary-cache/asynchronous baseline is not yet complete.

## Profiler correction and interpretation

The frozen `stage()` pops NVTX before recording/synchronizing the ending CUDA event. Consequently kernel work can extend beyond its host NVTX range. **Intersecting kernels with these NVTX ranges truncates asynchronous tails. Do not derive CPU-launch gaps from those intersections.** Independent review instead attributes complete kernel intervals through runtime launch correlation IDs inside counted stage ranges and takes their union.

| Diagnostic B32 run | Correlation-attributed complete kernel union | Counted CUDA-event envelope | Same first formal P3 window envelope |
|---|---:|---:|---:|
| A | 364.398 ms | 399.004 ms | 398.776 ms |
| B | 517.708 ms | 599.405 ms | 578.807 ms |
| C | 998.514 ms | 1078.002 ms | 1073.516 ms |

All profiled/formal first-window candidate and answer arrays match exactly. Profiler runs deliberately use FUNCTIONAL supply; their read-completion model cost is zero and must not be interpreted as actual hardware I/O. Their timing remains profiler-disturbed and cannot establish a removable overhead bound. All captured kernels have runtime correlations. B's full-capture kernel union is 517.755 ms; approximately .047 ms lies outside the selected counted-stage attribution.

The dominant kernel name is `DeviceMergeSortMergeKernel`: about 205.929/275.036/589.723 ms for A/B/C respectively, before other merge-sort stages. This identifies the **current implementation's** sorting work as substantial. It does not prove an intrinsic ANNS GPU bottleneck: native IVF-PQ and stronger top-k implementations remain required comparisons. Event envelopes, runtime API intervals and kernel intervals overlap and must not be summed as disjoint components. None of these unions measures SM utilization, bandwidth saturation or occupancy.

## Disposition

No saved-output, budget, source-freeze or clock-accounting failure was found in this pilot. The profiler NVTX truncation is a real instrumentation limitation, corrected analytically here without changing historical captures. Retain this limitation with any profiler plot. Do not use these results to decide whether HBF controller changes are necessary, extrapolate to other budgets, or claim the full requested experimental matrix is complete.

The newly prepared native resident IVF-PQ baseline was separately source-reviewed before GPU launch. Its initial warmup sorted FP32 while the measured reranker sorted packed uint64 keys; the revised source now uses the identical refine helper, dtype and size, and includes first-window trace/read phases and dependency hashes. The revised prelaunch check passed; it is not itself an execution result.
