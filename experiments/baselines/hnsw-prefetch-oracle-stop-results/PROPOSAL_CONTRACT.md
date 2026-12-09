# Current-proposal conditional timing/filter oracle

Use proposal_adapter.run_case with oracle_mode='proposal', instant_prediction=True, zero_prediction_cost=True, lookahead in {1,2,8,128}, reclaim_codes optionally True. Keep oracle_start at its default l0_only; the proposal mode never obtains targets from upper-navigation admission knowledge and does not use the future-policy start switch.

The original PQ policy generates preissue and prepare lists once at each wave entry using the current query, surrogate rankings, cache state and ready gate. They are deduplicated into one current-wave proposal list. The oracle may DELETE targets with no strictly later owner demand, DELETE targets first used beyond lookahead waves, and SORT survivors by exact first future owner-use time (ties preserve original proposal order). It then makes one physical prefetch-issue call. Every wave asserts selected is a subset of that wave's original current-state PQ proposals. The future trace never contributes a new page identity.

This is an optimistic conditional oracle: it knows future use time and gets prediction/scoring and its future-use filter for free. Physical speculative windows, banks, channels, cache capacity, source-reference lifetime and exact GPU work remain unchanged. It can benefit from precise within-window prioritization and reduced too-early occupancy, but cannot recover a missing target.

Merged generation is valid here because idle=False is required. The base CausalPolicy preissue is queue-only; prepare reads host readiness and only reads outstanding in the disabled idle branch. No physical I/O completion occurs between preissue and prepare inside one original start_wave call, so host state is unchanged. Moving prepare into the preissue callback therefore adds no target-information advantage beyond the requested timing/filter oracle. Both base phases execute once. The wrapper hides approximate-scoring counters and returns zero preparation cost, so it creates no GPU prediction job.

Cache/ready-gate feedback remains enabled across waves and across queries. Therefore raw PQ proposals may differ between experimental trajectories; the subset guarantee is relative to the same wave and same live state, not a globally fixed recorded proposal trace. Original PQ parameters, including the physical window, stay unchanged.

Owner-futureless removal may discard an opportunity used only by another query. A true future target can still be physically unused, evicted, or reread. Counts in proposal_timing_stats concern logical per-wave union proposals, not physical reads.

No tested horizon or earliest-use greedy ordering is a certified global optimum. A negative result supports stopping these tested timing/filter improvements; it alone is not a mathematical upper bound on all schedules.

Validation: four toy cases verify subset, deduplication, earliest-use ordering, horizon removal, never removal and exactly one base.prepare call; eight remote32-query smoke cases cover horizons1/2/8/128 with retained/reclaimed code memory. Every case preserves29,993,216B and mandatory exact task count, with zero prep/score GPU tasks. Every actual wave checks subset and raw_union=selected+never_removed+beyond_horizon_removed.
