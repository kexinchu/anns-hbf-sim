# Physical coalescing versus search feedback

2026-11-18. Literature and local source audit; no new runtime measurement in this review.

## Finding

Physical coalescing does not inherently violate search correctness. It can delay useful feedback or commit speculative bytes before later feedback could prune them. The relevant question is whether this loss survives priority admission, bounded concurrency, incremental completion handling and issue-time rechecking. Generic stale-feedback and FIFO-priority claims are already covered.

Separate three operations:

1. Deduplicating candidates in one physical page: the page is already the minimum read unit; merging alone need not add an I/O dependency. Waiting to discover all page members can still delay submission.
2. Combining multiple pages into one extent: members share a request completion boundary. A valuable page may wait for grouping or a larger read; lower-value neighbors become committed along with it. Actual latency effects require device measurement, not an assumed linear bytes/latency model.
3. Waiting for an entire query's reads before delivering any records: an API barrier independent of whether pages were coalesced. Removing this barrier is an ordinary baseline, not a new mechanism.

For fixed-candidate exact reranking, order alone does not change final output (with deterministic ties), and there is no read-pruning feedback unless the algorithm explicitly provides valid exclusion information. For adaptive pruning, earlier exact distances can tighten the threshold. For graph traversal, completed nodes expose neighbors and change future candidate discovery. Probabilistic bounds and approximate stopping additionally require measured quality controls.

## Primary-work coverage

- RaBitQ-SSD §4.3 already combines same-page coalescing, minimum-lower-bound page priority, bounded outstanding reads, and issue-time threshold rechecking. Its FIFO ablation directly establishes that scheduling order changes read demand. Appendix B distinguishes valid-bound exact reranking from probabilistic-bound and approximate-drain order sensitivity. This is the closest adversarial baseline; do not relabel its contribution as feedback-aware I/O.
  https://arxiv.org/html/2610.02652v1
- Recast §3.2 selects its refinement set in memory, then sorts disk locations and merges same/adjacent pages. Subsequent I/Os are independent in that described algorithm. Adding adaptive feedback changes the algorithm; its benefit must include the costs of maintaining and using bounds.
  https://arxiv.org/html/2611.02765v1
- PipeANN §3–4 already consumes asynchronous graph completions, adapts pipeline width, and interleaves issuing a read with exploring a node rather than blindly refilling every released slot. It is a baseline against generic batch-barrier and stale-candidate arguments.
  https://www.usenix.org/system/files/osdi25-guo.pdf

## Local evidence boundary

The previous CPU/SSD replay fixes 20,000 candidates per query and has no bound-driven demand changes. Its native io_read_ex waits for batch->remaining==0 before returning (native-anns-io-diagnosis-2026-11-18/native_io.cpp, line 310). Consequently, reconstructed early page readiness is not feedback actually consumed by search. The observed 8–15 ms final-shortlist-winner tail is not a legal cancellation opportunity. Existing results neither prove nor refute the adaptive-search hypothesis.

## Narrow surviving hypothesis, not a design claim

After semantic-priority admission and ordinary incremental processing, cross-page extent formation may still couple a valuable feedback-producing page to neighboring pages that would become unnecessary once that feedback is consumed. The hypothesis is useful only if real traces exhibit this coupling often enough to outweigh the measured benefit of fewer requests.

An illustrative causal case (not measured): current top-1 threshold 100; page A's already-known bound is 1 and actual distance is 10; adjacent B has bound 50. Reading A first can legally prune B; issuing A+B commits B beforehand. A normal page-priority scheduler already solves this example, so the example is not evidence of a novel residual. Larger extents may nevertheless be faster, and must be measured.

## Minimum discriminating experiment

Use a real adaptive engine on CPU+SSD. Do not simulate feedback by sorting known final winners. Keep candidates/bounds, memory, CPU, cache policy and quality contract matched; graph schedules must regenerate downstream work.

Compare: (A) native RaBitQ-SSD-style page priority plus bounded concurrency and issue-time recheck; (B) A plus ordinary bounded adjacent-page coalescing anchored on the next priority page; (C) B with a simple size/priority-distance cutoff and incremental completion consumption. Include Recast-style preselected independent refinement as a full-system alternative at matched recall and memory, rather than forcing it into an identical pruning algorithm. Match both in-flight bytes and request-depth limits, and show the tradeoff frontier when they cannot both be saturated equally.

Trace discovery, page/extent membership, online bounds, threshold versions, SQ preparation, actual submission, completion observation, rerank completion, and feedback consumption separately. Distinguish delaying submission, waiting for extent completion, and delaying consumption of completed data. A generic timestamp called read_begin is insufficient.

At matched real prefixes, replay legal policy interventions with downstream decisions recomputed. Validate end-to-end with native executions. Attribute extra issued work to stale thresholds only where the earlier available bound and updated threshold justify pruning. Canceling an already issued request is not assumed to save physical work.

Gate: proceed to design only if a reproducible quality-matched latency/throughput residual survives C, with measured feedback delay causing additional work and online information that a mechanism can exploit. Stop this mechanism if simple cutoff/priority policies cover it, if memory-side selection makes feedback irrelevant, or if feedback savings do not exceed lost I/O efficiency. A null result still identifies the applicability boundary.
