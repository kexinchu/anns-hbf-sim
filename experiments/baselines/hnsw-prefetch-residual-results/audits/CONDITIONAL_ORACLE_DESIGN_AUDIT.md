# Conditional oracle design audit

2026-11-16; remote-only design audit by cheap_predictor. No new confirmation latency evaluated.

## Definitions and minimum discriminating interventions

The existing conditional page oracle holds predictor memory allocation/pins/LRU fixed, but has zero address scoring cost, immediate issue, validation-selected window/horizon, future page usefulness filtering and demand-order ranking. It is therefore NOT an isolated parent-error oracle. The full-pool oracle additionally reclaims code memory for cache. Neither policy is a proof of the optimum schedule: future demand order can still incur nonpreemptive conflicts or premature eviction.

Use four cells at fixed layout, ledger, pins, LRU, window, wave-entry release and compute cost: predicted parents versus true-next-parent promoted to first; with versus without future-page usefulness filtering. Keep remaining ranks and stable padding unchanged. This identifies conditional identity and usefulness effects and their interaction. Because this panel fixes predictor cost to zero, it diagnoses the residual after cost removal, not the whole observed PQ-versus-oracle latency gap. Report the separate measured-cost to zero-cost bridge.

Future-page filtering must be PAGE-level: map currently legal neighbor vector IDs to physical pages, then intersect with future demanded pages. A candidate vector never visited later can share a page with another vector that is visited; dropping the former at vector level falsely loses a useful page. A page's future horizon/deadline uses future waves, excluding the current wave, with the same convention across arms. Known current visited/upper filtering happens before the oracle and remains unchanged.

A parent-identity oracle knows the next actual expansion only, chooses among currently exposed parents, and generates their already-visible neighbor lists using the same visited snapshot. It must not invent addresses for an unexposed future parent or automatically filter irrelevant pages. Record next-parent candidate coverage. Ranking ALL currently exposed parents by future expansion sequence is a stronger future-sequence oracle; it is not merely a perfect next-parent predictor. Top-2 current candidates is not the next two future expansions.

The queue0-plus-frontier versus queue8-plus-frontier distinction is a separate candidate-coverage intervention. Keep it fixed in identity comparisons. Expanding queue coverage is a separate bridge, even when exact known queue distances are free. Existing traces retain only eight queued parents, so no claimed queue16/32 comparison is supportable without retracing.

For the width question, compare K1/K2/K4/K8/all under fixed parent ranking, candidate universe, gate, schedule and memory; maintain the same outstanding page window. Width changes admission contention and physical cache state, not just recall. If ranking the future parent sequence, label that stronger oracle explicitly.

For realizable scheduling, a separate 2x2 predicted/true-next-parent by serial decision/queue-first asynchronous issue keeps scoring cost and code footprint fixed. Queue-first emits known candidates immediately, then adds PQ neighbors after paid scoring. Enforce the same outstanding budget throughout; do not cancel wrong in-flight reads for free. This panel is necessary before concluding that observed poor hybrid latency excludes every compatible asynchronous design.

## Interaction and readiness

Report paired deltas and the two-factor interaction T11-T10-T01+T00. Parent accuracy, candidate width, issue timing, bank serialization and cache eviction interact; their standalone savings must not be added into a percentage decomposition. Hardware wait telemetry can overlap and is not an additive attribution of total latency.

Keep the ready gate unchanged for total policy comparisons. Each intervention alters its own host cache, therefore it can alter which waves are ready. Comparing accuracy or latency only on each arm's self-selected non-ready waves creates selection bias. For descriptive subgroup attribution, label all logical query/waves using readiness from a fixed reference policy and report both arms on those same labels. Holding a reference gate decision fixed is an artificial controlled diagnostic, not the causal deployed policy. Removing the gate is a separate bridge.

For hardware diagnosis, fixed-policy real hardware, unlimited bank slots, parallel senses within each bank, and both form another 2x2. Unlimited slots isolates capacity only; parallel senses relax serialization and is an explicitly unrealizable hardware counterfactual. Preserve channel bandwidth, credits, transfer size and common compute. Do not interpret this panel as a realizable algorithmic gain.

## Strong ordinary baseline range

Tune each layout and total pool independently on validation, not transfer Gorder's chosen family/configuration to Porder without checking alternatives. A bounded stronger range is queue width {1,2,4,8}, speculative outstanding window {8,16,32,64,128}, train-hot pin fraction {0,.25,.5,.75,.9}, plain versus bank-idle admission, and optional skip-bank-resident admission. Include no-prefetch. Screen on a fixed validation32 subset, rerank finalists on all validation256; use the same selection rule for mechanisms. Cache metadata and pins remain charged and train-only; baseline reclaims the PQ code/codebook/scratch footprint within the same total pool.

The strongest compatible control also includes causally early exact scoring of upper/pinned/host vectors and completion-triggered exact lookahead for the arriving current frontier, with ordinary queue prefetch already issued. These are mandatory computations moved earlier, so credit reuse at the barrier. Count kernel/launch/controller costs; a zero-cost completion scheduler is a diagnostic optimistic control, not measured deployable performance. No necessity to exhaustively cross all tuning factors with all oracle factors: freeze the ordinary winner, then run small paired diagnostic panels.

## Remaining independent confirmation set

Reserved 527 queries, after 9472 used IDs and one remaining old-content alias (ID2017). All 527 contents unique and disjoint from every used query content. No overlap with any existing materialized query-ID split found under the remote experiment root. Exact list: confirmation527_query_ids.json and .npy; reservation checks and hashes: confirmation527_reservation.json. No trace, score, or candidate latency generated. Existing declared drivers use only earlier validation/fresh files; this supports no recorded prior use, not a proof against unrecorded execution.

Release these queries only after a realizable mechanism, strongest ordinary baseline, budgets, cost profile and validation-only configuration selection are persisted. They are the final confirmation set, not another tuning round.
