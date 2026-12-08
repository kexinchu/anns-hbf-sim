# v16 prefetch trigger comparison — frozen before runs

Same v15 simulator, A6000 GPU1, 10M full-vector graph, beam128/width64, 20us HBF sense, B1/B8. No new parameter sweep; no oracle online features.

Modes: 0 no-prefetch; 3 v15 naive top-parent1 ready-only piggyback; 4 same proposals only while best chosen parent is in current committed top10 (query-progress gate); 5 neighbors of the best committed unexpanded frontier node left after choosing64 parents (future-demand lookahead). Dedup/exclude seen,current demand,previous proposals. Max64 proposals/wave and64 outstanding/query. Mode5 is early scoring/exploration, NOT transport-only or exact no-prefetch semantics. All new modes inherit v15 scoring/merge/termination.

Mode4 tests suppression of late low-value speculation with no new launch. Mode5 tests replacing cross-page frequency with scored frontier evidence. Its predictor may be displaced by new demand results; no guarantee of future demand.

Smoke q80 and B8 q80..87 + CPU replay first. Formal q144..175,2 reps, B1/B8, rotated order and full warmup; these are previously examined historical queries, not pristine holdout. Report every mechanism, do not select on test then hide failures. Same recall>=.95 aggregate and baseline; per-query latency, reads, rounds, score, merge, control, overlap. CPU verifies proposal sets and exact frontier replay/final top10; event audit checks ready visibility and conservation. Full GPU frontier128 is not directly exported.

Implementation amendment before final measurements: initial mode5 used a single-thread frontier scan. Complete B8 repeat0 showed inflated control cost. Replace with equivalent block-parallel minimum eligible rank, preserve all policy choices. Archive initial partial measurements as implementation-diagnostic, rerun all modes/repetitions; do not pool timings. No thresholds or query choices changed.
