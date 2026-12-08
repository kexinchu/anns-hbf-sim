# Prefetch oracle and primary-source baseline audit

This experiment holds HNSW expansions, returned answers, the shared physical layout, bank mapping, and hardware budget fixed. It studies speculative page service, not a change to search order. Latencies are dependency-aware model replay, not measured HBF end-to-end latency.

## Three different information sets

1. **Causal policy:** current candidate heap contains only distances already computed. The current parent has been popped; current demand vectors have been marked visited, but their distances have not returned. Predictions are graph neighbors of the remaining top candidates, excluding already visited and HBM-resident vectors. Current frontier outcomes must not enter the predictor.
2. **Candidate-restricted future oracle:** receives the same candidate-neighbor page set as the causal policy, but knows which pages are demanded later and their next demand order. This diagnoses selection uncertainty conditional on address discovery. It cannot prefetch a future page absent from the present candidate set.
3. **Full-future address oracle:** knows the complete future demand-page trace for the current query. It may issue those pages before their graph discovery, beginning at query time zero. This is an oracle because the future distances and ensuing expansion decisions are unavailable to a legal online predictor. A realizable schedule under this information gives an achievable clairvoyant reference, not proof of globally minimum latency.

All policies retain the same bank slots, sense serialization, channel transfer bandwidth, outstanding credits, host-cache limit, admission controls, and prefetch budget. A sweep over lookahead and budget reports each feasible point. No pre-query warmup, cost-free sense, instantaneous transfer, unlimited pinning, or free secondary buffer is permitted. The runtime must count all issued speculative work, including requests still active at answer completion; report answer latency and drain/service work separately.

The previous test-fitted shared-layout oracle changes vector/page/bank placement and uses demand-only execution. It is not the denominator for a fixed-layout dynamic-prefetch capture ratio. For a common layout and resource budget define capture = (demand_only_latency - practical_latency) / (demand_only_latency - full_future_reference_latency). Also report improvement over the strongest validation-selected ordinary prefetch baseline. Capture can be negative; an achieved future scheduler does not establish a universal upper bound.

## Primary-source prior mechanisms

- **VeloANN, section 4.1:** asynchronously preloads records of the top-B candidates in each iteration; a dedicated prefetch coroutine shares the buffer-pool loader. Section 4.2 additionally changes search order by choosing cached candidates among a lookahead set. Thus candidate-ranked prefetch itself is established. Our vector-neighbor prefetch adapts this principle to the fixed-order HNSW/HBF representation, and is not a reproduction of VeloANN's full system. Source: https://arxiv.org/html/2602.22805v1 (sections 4.1–4.2).
- **PipeANN:** issues asynchronous reads from the current nearest candidate pool when its pipeline has space, without waiting for current exploration. Its dynamic-width design starts narrow and expands as speculative work becomes useful near convergence. The published implementation uses an initial width of 4 and increases width when a usefulness estimate exceeds 0.9 after entering convergence. It also alters graph-search scheduling. Source: https://www.usenix.org/system/files/osdi25-guo.pdf (sections 3, 4.2.3, 4.3).

A credible strongest compatible baseline therefore combines Gorder/Porder layout with top-ranked candidate-neighbor prefetch, bounded outstanding work, duplicate suppression, cache awareness, and idle-bank/pressure throttling; budgets are selected only on validation. An overlap/pressure heuristic must beat that combination, not only demand-only or unthrottled prefetch. Full PipeANN/VeloANN order-changing search would need a separate equal-recall experiment.

## Counterfactuals needed for interpretation

- Full-future vs candidate-restricted oracle isolates unavailable addresses from wrong candidate/page ranking, subject to the chosen scheduler.
- Candidate-restricted oracle vs strongest ordinary policy measures selection headroom.
- Same predictions with normal banks vs relaxed bank service is diagnostic only, not a realizable gain.
- Same predictions with finite vs infinite retention isolates capacity pressure; the latter is not a same-budget baseline.
- Wrong prefetch means issued page never demanded before eviction or query end; distinguish timely useful, late merged, and wasted transfers. Count senses and bytes, not only hit rate.
- With zero compute between frontier barriers the simulator exposes only I/O overlap. Actual end-to-end gain needs measured distance, graph, heap, and prefetch-control costs; those costs must not be silently treated as zero in a product claim.

## Independent simulator audit

Reviewed initial `simulator.py`: both oracle callables and causal string policies traverse the same admission loop, global outstanding prefetch window, finite bank FIFO, credit accounting, serialized nonpreemptive sense, and serialized channel output. Full-future policies do not alter graph execution, layouts, or returned vectors. Reads are issued only at frontier boundaries, which further limits the achieved future-information schedule. A request already in flight is merged into demand. Trailing speculative work is drained and reported separately from answer latency.

Sanity check: eight unique pages mapped to one bank, one-page frontiers, host capacity two, no initial state. Empty-candidate restricted oracle exactly equals no-prefetch replay. Full-future oracle incurs exactly eight senses and eight full-page transfers, completes in 21.9306667 us, exceeding the unavoidable 21.76 us bank sense work. Demand-only takes 23.1253333 us. This tests that future knowledge does not erase serial bank work; it is not workload performance evidence.

Caveat: equal-time event completions are processed one by one, and progress can choose a transfer before every other same-time ready event has been inserted. This is a deterministic feasible event tie-order; it does not guarantee the best demand-priority scheduler. Do not elevate the feasible full-future result into a lower bound.

Scheduler audit correction: full validation parity exposed ready-queue/event tie ordering differences against the established demand-only replay. The simulator owner restored natural FIFO readiness and equal-time bank/page ordering, then checked all 256 validation queries at host-cache capacities 0/32/256 (maximum discrepancy below 7.67e-13 us). The interrupted preliminary oracle grid is retained under `invalid_pre_tiefix/` and is not final evidence. `run_oracles.py` was restarted after scheduling was frozen; no held-out oracle results had been inspected before that correction.

## Interval for the fraction of true oracle improvement captured

Let T0 be demand-only mean latency, P practical mean latency, L the mean valid relaxed lower bound, O the unknown mean optimum with full future knowledge, and W an achieved feasible future-information schedule. All use the same fixed shared layout and physical budgets; selecting a 64-request window is permitted within the common 128-request maximum. Per-query schedules are independent with cold query state, so averaging preserves L <= O <= W. For positive delta = T0 - P:

    delta / (T0 - L) <= delta / (T0 - O) <= delta / (T0 - W).

Thus report an interval for capture of the unknown true oracle gain, rather than call the witness ratio exact oracle capture. The upper endpoint can be clipped to 1: the optimum can imitate the practical schedule. More tightly, replace each query's W with min(W_i, P_i) before averaging. The bound must use the same modeled latency scope; adding unmodeled host compute to only one method invalidates it.
