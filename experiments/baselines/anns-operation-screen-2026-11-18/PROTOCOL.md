# ANNS operation-level CPU/SSD screen

Scope: exploratory tests on kexin-server, not an end-to-end ANNS benchmark or a new mechanism claim. Reuse all eight consecutive queries with detailed demand records from the audited BIGANN-1B 8B/R20k trace. Candidate generation is frozen; new execution performs real O_DIRECT reads, record gathering and exact CPU reranking. No GPU is used.

Question: does minimizing bytes conflict with making required candidate data available, even after ordinary batched asynchronous I/O? Distinguish request-count overhead, observed completion distribution, and an unavailable future-top10 oracle. A final-winner arrival gap is NOT a safe early-termination certificate.

Intervention: existing per-device io_uring backend, global depth 32 (16/device), four caller slots, cache zero, maximum extent 64 pages. Compare gap0 and gap8 in ABBA order, all eight queries each time. Preserve exact demanded pages, candidate record identities, integer distances and final deterministic top10. Reserve equal maximum page/event arrays. Account gap bytes. Do not modify existing library or data. Record CPU time, elapsed completion, extent enqueue/start/read/copy timestamps and per-candidate completion (both pages for spanning records).

Check all extent-to-page coverage, timestamp order, all required page/record completion, identical payload hashes and exact final outputs across runs. Save input/library/source hashes, full events, per-record readiness/distances, all runs and diskstats. Repeat trace-off only if a mechanism/throughput claim is to be made; this first run is a detailed diagnostic with identical instrumentation, not a low-overhead serving-capacity claim.

Interpretation: improved gap8 alone is ordinary coalescing, not novelty. Early true winners alone are hindsight, not legally avoidable reads. If available metadata cannot justify avoiding remaining work, stop the completion/termination mechanism claim. Explicitly separate missing algorithm evidence from storage costs. No device settings, cache dropping, writes to source files, root tracing or synthetic hot/slow state injection.
