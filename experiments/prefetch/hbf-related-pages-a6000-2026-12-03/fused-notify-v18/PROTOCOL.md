# v18: fused sparse notification x query-local demand priority

Frozen before smoke results. Parent v17; identical data, physical HBF/HBM configuration, normal traversal, scoring and final merge semantics.

Modes:0 no prefetch;6 v17 immediate transport;8 fused/sparse signal only;9 query-round-robin admission only;10 both. Formal: B1/B8, q144..175, two repetitions with rotated/reversed mode order, full warm q48..55, GPU1 A6000 guard.640 searches. Average recall>=95%; per-query IDs, demand waves, rounds and scoring counts must equal mode0.

Trigger remains batch maximum exact key improving running wave maximum and beating previous committed top10. Same cached adjacency and seen/attempted filters. At most64 active predicted pages/query;8192 staging frames;1024 mandatory-page score batches; no speculative scoring.

Fusion: the required advance kernel also reduces the completed batch and extracts successors. There is no separate extraction launch. It writes a mapped host mailbox only when at least one new page exists. A device-resident monotonically increasing sequence identifies publications; the CPU compares it at the already-required child completion event. Empty batches still pay actual GPU reduction/advance cost but perform no mailbox stores/system fences or additional notification. No CPU mailbox reset or free device-to-host audit copy is used. Distance computation keeps the original kernel/arithmetic and timing events.

Admission: round-robin among queries, selecting each query's own demand first. If that query has no queued demand, its queued prediction can use the turn even if another query has demand. No increased frame or prediction budget. Unpromoted speculative frames are capped at min(64*B,frames/8); this equals the existing aggregate per-query bound for normal8192-frame B1/B8. The bound preserves demand capacity in tiny-frame stress. Predictions do not block merge/termination; expiry and physical drain remain as v17.

Cost/model boundary: all GPU service, including advance/selector/nonempty notification, is freshly measured, then consumed by the existing event simulator. All reads and HBM visibility are handled by the same physical model. No latency is computed by subtracting an assumed overhead. Simulator functional gather/argument setup and host event/queue bookkeeping keep v17's exclusion boundary; CPU arbitration is not independently calibrated as a production service. Results are co-simulation response latency, not deployed HBF wall-clock or a steady-state throughput claim.

Independent CPU audit reconstructs even suppressed source events and asserts exact proposal sets; notification count equals nonempty proposals for8/10. Event audit checks local/global demand priority, speculative-frame bounds, visibility, draining and conservation. Stress tests cover delayed reads, small staging frames, tiny score batches causing wrong predictions, and B8 tiny frames. Stress parameters never enter formal averages.

Ablations compare8 vs6 (signal),9 vs6 (admission),10 vs8/9 (interaction), and every mode vs0 (net benefit). Timing changes may change score-batch membership/proposals; record this rather than claiming identical prediction sets.32 historical queries are a bounded evaluation, not a new external test set or global optimum.

B1 admission-only is a negative control: with one query, query-local demand priority makes no new grants versus global demand priority. Any B1 mode9/mode6 timing difference must not be credited to scheduling unless actual actions differ. Report fair_grants and compare fresh-source proposals/notification behavior as well as latency.

Uncertainty: retain query-cluster intervals descriptively, but use arrival-group cluster intervals for B8 conclusions (four groups of eight, averaged over repeats). Queries sharing one burst are not independent resource/timing observations. No precision claim beyond this small workload.
