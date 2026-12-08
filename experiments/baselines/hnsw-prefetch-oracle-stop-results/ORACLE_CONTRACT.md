# Conditional oracle contract

All execution and tests are remote-only on cloudsys/kexin-server. The original engine and adapter are not modified.

API: oracle_adapter.run_case accepts all prior shared_adapter.run_case arguments and:
- oracle_mode: causal, owner_filter, future, no_hbf.
- reclaim_codes: default False. True uses the ordinary memory ledger, deleting code/assets/PQ scratch; causal target rankings are provided as free zero-storage oracle information. This restores raw-page capacity at the SAME total allocation, not extra cache on top of PQ code.
- zero_prediction_cost: default True, uses prior zero execution duration profiles. Must be True for reclaim/instant/future/no_hbf.
- instant_prediction: default False for exact legacy-free parity. True preserves base target generation and ready-gate feedback but hides approximate-scored/prep counters from the event engine and returns zero cost. It enqueues NO prediction GPU jobs. Zero-duration queued score is NOT synonymous with instant free information.
- lookahead: 1,2,4,8 (also supports16/32/64/128), only meaningful for future.
- oracle_start: l0_only or admission. l0_only permits first issue at the initial L0 placeholder, preserving all upper work. admission immediately targets the first nonempty pin-filtered L0 demand wave and its following lookahead waves while upper work is running, then rolls with the current L0 stage. This assumes knowledge of the eventual upper endpoint and L0 path.

owner_filter keeps a proposed page iff this owner has a strictly later trace demand for it. It can drop a page useful only to another query. It eliminates owner-futureless proposals, NOT every globally useless physical operation. It also frees window slots for other proposed pages.

future supplies the true demand page sequence, ordered by earliest next use, including targets the PQ predictor would miss. Comparing it to filtered PQ mixes missing-target/identity correction and lookahead changes. Horizon comparisons also change the speculative working set. They are not additive single-cause latency components.

Caches, inflight merges, bank slots, channel credits, transfer/sense costs, physical speculative windows, source references, and mandatory exact stages remain in the unchanged shared engine for all modes except no_hbf.

no_hbf replaces physical demand lists with empty lists but preserves every mandatory exact stage and its measured gather/staging/exact cost. It is an explicit resource relaxation, NOT a same-physical-budget implementation. Its fixed greedy GPU batching replay is a heuristic witness rather than a certified optimum: earlier readiness can alter batching, so individual response times need not be monotone.

Likewise no executed future policy is a proof of the best possible clairvoyant schedule. Bound and stopping claims must distinguish witnesses from certified relaxations.

Smoke audit: 11 remote 32-validation-query cases; legacy-free full event-result parity; identical total budget29,993,216B; same mandatory exact-task count; instant/future/no_hbf have zero score/prep task count; no_hbf has zero sense count. Unit cases cover owner-future filtering, earliest-use ordering, start stage, disabled mode, and immediate L0 target visibility from admission.
