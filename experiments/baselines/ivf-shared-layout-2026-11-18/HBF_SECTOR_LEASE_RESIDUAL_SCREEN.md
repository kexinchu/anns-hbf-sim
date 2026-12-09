# HBF sector residency: residual screen

Discussion only. No source implementation, query evaluation or experiment was run for this review.

**Decision: no defensible new mechanism is demonstrated by the current IVF evidence.** A per-page sector-demand lease is not presently a residual beyond ordinary bank-aware admission, coalescing and retained-payload reuse. This rejects that proposed contribution, not the possibility of useful HBF-aware engineering or of a different HNSW causal workload.

## Observed evidence

The implemented IVF dependency is route → ADC/final top-R → complete page masks → responses → all-arrival raw scoring. Raw scores do not expose additional requests. The frozen q1793/q111 sector replay performs 13,678/13,724 senses, exactly one per distinct demanded page; subsequent commands to that page use its protected slot. There is therefore no observed repeated sense for a later frontier for a new lease to eliminate. These are modeled stages, not physical bank-tag measurements (`IVF_FRONTIER_CAUSAL_REVIEW.md`, `SECTOR_RESPONSE_MODEL_CONTRACT.md`).

The same replay supplies an instructive existing counterexample to a *weak* protocol baseline: at the declared 16 commands/us/channel sensitivity, S64 takes 272.601/270.376 us while supported contiguous bursts take 199.506/185.844 us. Bytes and senses do not change. Ordinary burst coalescing already reproduces that gain; neither the assumed command rate nor burst support establishes a new HBF mechanism or measured endpoint benefit.

Draining requested sectors does not imply physical page erasure. The model retires a protected reservation; it does not establish whether a hardware tag survives until another fill. Equally, retained GPU/GDDR sectors need no second HBF request. Confusing either fact with a bank hit creates an artificial opportunity.

The completed fixed-demand geometry replay is already 194.213 us versus its own resource lower bound of 194.140667 us on the fixed64 mean. Thus even an ideal scheduler for those same demands has only 0.072333 us mean headroom, approximately 0.037%. This is a conditional model ceiling, not a hardware bound across changed candidates or representations. It rules out a large scheduling-only explanation for this particular result.

## Strongest conditional candidate—and why it currently fails

A hypothetical witness would be: a real result-dependent event first reveals a previously unrequested sector of page P; P was sensed earlier; the sector is absent from GPU storage; intervening fills overwrote P; a legal earlier action using only already available information would have kept P without greater critical interference. No current same-query artifact demonstrates this sequence.

The proposed minimal action is to delay overwriting P until a declared consumer releases it. But an ordinary host scheduler can withhold conflicting bank admissions and release them on the same event. Given identical revealed information, bank mapping, two slots, command credits and dependency graph, its issued command sequence can be identical to the lease policy. The lease neither removes a sense that this scheduler must perform nor reveals the future. A controller-side implementation might reduce control overhead, but that requires measured control-path evidence; it is not a new scheduling capability.

A threshold recheck immediately before physical sense commitment is a different conditional control placement. It requires an actual raw-score update that invalidates a queued request before sense, plus an interface window where the controller can suppress that sense but ordinary host queueing/rechecking cannot. Current fixed-R/all-arrival artifacts supply neither event. An oracle upper ceiling could count only such already-issued, not-yet-sensed requests made unnecessary by legally available thresholds, preserving dependency and resource costs. Zero eligible critical-path senses kills that placement; a positive ceiling alone would not establish novelty or implementation feasibility. This is a description of missing evidence, not an authorized experiment or an asserted observed witness.

The strongest compatible comparison must additionally permit ordinary bounded full-page prefetch/staging, useful-sector GPU retention, deduplication, page draining/refill, bank-aware admission and the already reviewed adaptive-refinement policy. Full-page staging must pay bytes and memory; the proposed lease must pay blocked fills and its control traffic. No artificial minimum retention interval or forced early eviction may handicap this baseline.

## One falsifier, only if an existing causal witness is found

First require a same-query chronological record of legal demand revelation, requests/sectors, score dependencies, GPU-byte ownership, bank fills/overwrites and final result. Without that record, there is no identified workload instance to execute this comparison on; do not manufacture one by concatenating independent queries.

On that fixed record, compare a lease policy against the strongest ordinary scheduler above, under the same physical and memory budget. Attempt to reproduce the lease's command sequence by host admission. **Kill the claimed mechanism if that sequence is legal for the ordinary scheduler**: any remaining gain is an implementation/control-overhead question. If sequence reproduction is blocked, identify the actual documented interface constraint and measure its charged latency before proposing a mechanism. Also kill practical promotion if charged whole-query completion does not improve at matched quality; a local sense reduction alone is insufficient.

The present screen already meets the first kill condition at the policy level and lacks an observed causal witness. It supports no HBF-specific novelty claim. Historical HNSW causal traces must be assessed under their own retained-byte and prefetch controls; this IVF conclusion cannot invalidate or stand in for them.
