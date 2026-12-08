# Single-query multi-warp scoring: frozen protocol

Paths 0/1/3/4/5 are ffma, mma (one warp), split2, split4 and candidate2. All five are measured in the same binary and assigned identically to A-demand, A-cache, B and C. The unused native-half2 branch remains present for source continuity but is not a comparison arm here.

- Single query; 9 CTAs x 256 threads, 8 workers, 4 pages/worker, 32 page credits, 64 MiB active page cache, same 10M graph and page layouts, original frozen search L. No extra reads or candidates to fill matrices.
- 2-warp split-K covers [0,112), [112,208); 4-warp covers [0,64), [64,112), [112,160), [160,208), with dimensions >=200 zero. Total MMA blocks remain 13/tile.
- Nonleader split-K warps write only valid partial scores to shared partial[48]. Warp0 retains its partials in registers. All 256 threads participate in one extra CTA barrier, then warp0 adds the other partials in FP32. Existing publication barrier is retained. No global partial buffer, atomics or cross-CTA reduction.
- Candidate split assigns pages0/1 (up to6 vectors) to warp0 and pages2/3 to warp1. Each live group executes the full K chain. Empty groups skip work. At most26 MMA instructions/tile, no cross-warp sum.
- Common final cached-candidate FP16-input/FP32-accumulator rescore and sort is retained for every arm. Its cost remains included. Changing K accumulation order requires all correctness/recall gates again; final rescore cannot recover candidates lost in navigation.
- Final compile: maxrregcount92, actual92 regs/thread, 44,448 bytes shared/CTA, 24 bytes stack, no spill loads/stores. Five arms share identical allocations and remain within the earlier92-register/49,504-byte shared envelope.
- Added scratch is192 bytes/CTA. Logical extra shared traffic for R valid vectors is8R(W-1) bytes: nonleaders write, leader reads. This is not a prediction of measured transactions or latency. New barriers and reduction are charged in normal query timing.
- Numerical probe includes random and noncontiguous pages, zeros, cancellation, large values, empty tiles/groups, single-candidate and sparse groups. The same score_rows helper is used in probes and resident search. memcheck/synccheck test60 boundary configs; racecheck tests the numerical probe.
- Full quality gate:160 configs =4modes x8existing queries x5paths; CPU checks numerical scores, parents, demand/fresh page sets, candidate admission and queue ordering. Performance runs start only when all gates pass and per-query answers/recall agree across paths.
- Same eight previously examined queries; exploratory comparison, not a new held-out population guarantee. No parameter sweep or query-specific tuning.
- Normal timing:9 repeats after warm-up, rotating path order over mode/query, external CUDA graph events include reset plus resident search and final rescore. Per-query medians are the independent analysis units. Host_submit_to_sync (historical field host_response_us) excludes output download.
- publish_us is a device timestamp immediately before EPOCH release; first_read_us is a page-slot allocation/service-start marker. Neither is a physical HBF transaction timestamp. Source backing is real A6000 GDDR6, not physical HBF.
- Profile separately: Nsight Systems/CUPTI and Nsight Compute source/SASS, warp states, memory and launch metrics. Calls0..4 are A-cache/query0 paths in ffma,mma,split2,split4,candidate2 order; calls5..9 are B/query0 in the same order. Replay runtimes are not normal-query timing.
- Exclusive GPU0 checks at entry and each launch group; GPU1 not used. nice19/idle I/O and one CPU BLAS thread. No global clock/driver changes, no interference with other processes.
- Preserve source, cubin, SASS, raw reports, logs, per-query NPZ and timing/request JSON/CSV, input hashes and failed/superseded checks. Shared-memory wavefront counts and source sampling will be attributed to actual instructions, not converted into microseconds.

## Final implementation selection

The root directory preserves the initial runtime-generic dispatch implementation and its full gates/timing. Its single-warp MMA arm regressed relative to the preceding implementation, indicating avoidable dispatch/address overhead. The specialized/ directory uses compile-time W and candidate-partition parameters, unrolls the small FP32 reduction, and removes dead branches. The final tables use only specialized/; the generic version is retained, not pooled into the final results. GPU resources remain92 registers and44,448 shared bytes with no spill. Both versions undergo independent full quality gates.
