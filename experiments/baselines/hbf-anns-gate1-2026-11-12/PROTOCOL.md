# Gate 1: strongest compatible existing mechanisms

Frozen before new experiments, 2026-11-12, America/New_York.

Question: after existing compression, filtering, caching, page coalescing and
bounded asynchronous execution, is there measured removable work that requires
a new mechanism? No controller change is assumed.

Evidence is split, not multiplied into an imaginary end-to-end implementation:

1. Native GPU execution on available real ANN corpora. First test resident
   compressed search; if quality is sufficient, raw-vector reads are optional.
   Record dataset, quality, complete index size, device allocation, search time.
   Available 10M datasets may fit this GPU even uncompressed: report this, do not
   impose an arbitrary tiny GPU budget to pretend otherwise.
2. Native CPU correctness plus an explicit small-data memory-envelope study,
   reusing the 383,844 x 128D FP32 InfoVQA geometric proxy and frozen 32/32 split.
   This is not a second independent workload and not above-HBM evidence.
   Combine existing PQ/PQR/RaBitQ representations with deterministic PQ-error
   screening when feasible, calibration-trained or LRU raw-page caches, and
   page-grouped finite asynchronous service. Charge screening metadata, cache
   payload and metadata, and all declared common resident state. Compare direct
   compressed answers under the same quality contract.

Quality for the local proxy: k=10 squared L2, mean tie-aware recall >= .95 and
at least 90% queries recall >= .90 on calibration; evaluation never retunes.
Budgets 16/24/32/40 MiB are declared logical sensitivity envelopes only.
Native GPU corpus quality targets: report .95 and .99 mean recall; select probes
and rerank width on a disjoint calibration split, report evaluation failures.
If native GPU API/environment cannot execute a method, document the exact gap;
do not silently replace GPU IVF-RaBitQ by a hand-written approximation.

Logical raw-page traces may be simulated with 64/256/1024 banks, 5/12/20 us
serialized sense, two staging slots, finite outstanding and independent channel
queues. These are model parameters, not physical HBF observations. All supplied
addresses in a post-scan phase are ready; do not claim intra-scan streaming from
sorted final IDs. Compare service time to a resource lower bound and distinguish
unavoidable first senses from re-senses and avoidable submission work.
Batch reuse includes only actually ready queries; no free online batch wait.
Whole-batch completion is not online p99. GPU stage overlap bounds are not
executed asynchronous serving results.

Selection: calibration-only quality and memory qualification; for local page
frontier minimize calibration cold misses, tie by smaller memory. Timings of
different implementations must not be ranked using page counts alone.

Decision:
- STOP a claimed mechanism in a tested envelope if an existing compatible
  combination removes its motivating work, or an admissible optimistic bound
  leaves <10% service-time headroom. 10% is a research-screen threshold, not a
  publication criterion.
- Do not claim a novel residual merely because physical compulsory senses,
  finite bandwidth, approximate-code scan or nearest-neighbor computation remain.
- Broad gate is NOT PASSED if no new residual is demonstrated. A missing
  above-HBM workload, native method, or device calibration is INCOMPLETE evidence,
  not a proof that all HBF+ANNS systems have no opportunity.
- Save code, raw outputs, input hashes, quality checks, results and limitations;
  no indefinite jobs or controller implementation follows automatically.
