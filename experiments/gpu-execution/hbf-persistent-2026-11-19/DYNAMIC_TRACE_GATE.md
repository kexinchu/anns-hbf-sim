# Dynamic-search evidence gate before expanding persistent execution

Decision recorded2026-11-19: retain B2048 GEMM/selection optimization as a separate track. Do not expand the persistent runtime based on small rerank kernels, kernel counts, or aggregate GPU idle time.

## Existing evidence audit

- `FINDINGS.md` / `trace_summary.json`: B2048's three traced calls leave4.36% of the outer range uncovered by GPU activity. This includes post-timing bookkeeping and is only an optimistic all-gap-removal ceiling, not a CPU-mediated dependency measurement.
- Frozen-candidate rerank excludes candidate generation and raw-vector fetch. Its persistent prototype did not beat native/Graph. It does not establish a benefit for dynamic search.
- `../hbf-throughput-audit-2026-11-18/IVF.md`: existing storage trace lacks GPU dependency timing.
- `../hbf-throughput-audit-2026-11-18/GRAPH.md`: CPU-HNSW decisions plus modeled GPU primitives are not a measured GPU-search DAG. Do not stitch those primitives and unrelated I/O traces into a counterexample.

No qualifying residual has yet been established by these artifacts. This document is a measurement/decision contract, not a new experiment result.

## Required real execution

Select an existing native dynamic search implementation in which measured search results determine the next candidates/frontier, refinement depth or termination. Preserve its original algorithm. Do not introduce CPU round trips or split an already device-resident traversal to manufacture gaps. Start with one workload and one replayable query cohort, retaining actual candidate-generation and data-fetch stages.

Compare native optimized execution, legal fusion, reusable Graph/Graph update or graph-family execution where supported, and ordinary asynchronous multi-query scheduling. Count parameter updates, CPU decisions, transfers and queueing. If the strongest native implementation already encloses the dynamic loop in a kernel, host-launch elimination is not a residual for that loop.

Use remote cloudsys/kexin-server only. Match index, query identities/order, candidate semantics, recall, memory/residency, arrival trace and concurrency. A fixed candidate replay can be a diagnostic control but cannot replace the real dynamic execution.

## Timestamp and dependency schema

For each real query and search step, preserve:

`query_id, step_id, parent_step_ids, actual_candidate_ids_hash, actual_candidate_count, decision_output_hash, termination_decision, arrival_ts, predecessor_done_ts, data_ready_ts, decision_ready_ts, resources_ready_ts, host_submit_ts, device_start_ts, device_end_ts, result_visible_ts, stream_id, correlation_id, bytes_transferred, outstanding_io, ready_queries`.

Tie CPU NVTX ranges, CUDA API correlation IDs, kernel/copy records and actual I/O completion events to one run. CPU/GPU clocks require a defensible correlation; do not subtract unrelated timestamp domains. Instrument result-dependent decisions without introducing a synchronization that the native path did not require. Compare instrumented and uninstrumented endpoint latency to bound perturbation.

Distinguish three moments:

1. Predecessor finishes: a device-side decision might now become possible.
2. Decision, data and resources are actually available: the existing implementation can legally submit the successor.
3. Successor begins on GPU.

A CPU decision interval is not automatically removable. Moving it requires preserving decision computation, data access and ordering costs. Similarly, launch-to-start delay may be queued useful work, not overhead.

## Gap classification

Classify critical-path intervals as data/I/O wait, necessary decision computation, CPU notification/submission delay, resource contention, deliberate batch waiting, or instrumentation/allocator overhead. Record overlap with useful work from other queries. GPU busy-union gaps alone are neither necessary nor sufficient for a removable request-level delay.

A candidate residual must have a concrete witness: real predecessor and successor, exact dependency and data-ready conditions, the baseline's reason for waiting, and an identified legal mechanism that can advance the successor. Report both per-query critical-path effect and server-throughput effect; spare GPU cycles at one arrival load may disappear at another.

## Minimal falsification experiment

Before adding a generalized persistent scheduler:

1. Run the strongest ordinary fused/Graph/asynchronous baseline on the actual dynamic workload. Preserve output and raw timeline.
2. Recompute its dependency-constrained critical path with only the specifically identified host notification/submission edges removed. Keep decision execution, I/O and resource constraints. This is a modeled conditional ceiling, not measured speedup; do not simply sum overlapping gaps.
3. If that ceiling exceeds measured noise and a separately measured implementation-cost envelope, replace **one identified dependency handoff** with the narrowest device-side mechanism. Do not build a new runtime first.
4. Re-run paired endpoint measurements with the same arrivals and quality. Charge queue publication/claiming, fences, polling, retained SM/register/shared-memory capacity, transport differences and displaced useful work.

Falsify the runtime direction for this workload if Graph/fusion already removes the gap; if the wait is required data/decision work; if another ready query already hides it at the target load; or if the narrow handoff's total cost consumes the measured benefit. Negative runtime results do not invalidate the separate GEMM/selection optimization track.

## Promotion rule

Expand persistent execution only after the narrow intervention produces repeatable net endpoint gain on independent queries at the target arrival/concurrency conditions, and the witness survives the strongest compatible baseline. Until then retain the current prototype as an experiment artifact, not the proposed system architecture. HBF timing remains modeled unless measured on actual HBF hardware; PCIe/SSD observations must be labeled accordingly.
