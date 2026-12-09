# Trained placement endpoint

The isolated `serve_endpoint_bridge.cpp` and `serve_endpoint.py` compiled and passed remote Python syntax checks. They reuse official cuVS 26.10 CAGRA kernels with mixed host/device VMM backing. Training selects actual 2 MiB graph/code chunks and 4 KiB raw-vector pages; source identity, algorithm, batch, candidate contract and search parameters must match the LFU manifest.

The common allocator cap is 1984 MiB, with 64 MiB separate physical reserve. Both current and peak ledger usage are checked. Sampled physical delta excludes initial CUDA context and must remain within 2 GiB. This sampling is not a proof of every untracked instantaneous allocation. Pinned host cap is 16 GiB; pageable CPU backing is separate.

A completed calibration requires three independent repetitions, each mean strict recall at least .965. Test mode requires the exact same source/library, placement hash and frozen configuration plus a complete qualifying calibration summary. Test queries are 4608:8704 and each repetition must reach .96. Failed runs are preserved, never averaged into passing gates.

Each process warms up using calibration queries 4096:4224 and independently compares all warmup candidate scores against CPU FP32 distances and exact `(distance, ID)` top-10 ordering. No warmup query is selected from independent test rows. Timing begins with query input staging and ends when result IDs arrive on CPU. Mandatory candidate safety checks, cache lookup, CPU gather, H2D, navigation and final scoring/selection are inside this directly measured wall interval. Expensive full-candidate uniqueness audits and artifact writing occur afterward and are not subtracted from a longer wall measurement.

Profile mode captures 128 test queries in an NVTX `capture_region`, with distinct navigation, candidate D2H, cache lookup, CPU gather, H2D, distance, top-k and result D2H ranges. It intentionally exposes post-result auditing/writing in the timeline too; distinguish those from the direct service-wall scope. Data-ready event intervals are stream intervals, not GPU kernel-active union, and mapped navigation includes remote PCIe stalls.

## Current qualification status

Uniform code-heavy PQ128/L2048/K1024 achieved calibration recalls .9662109375/.965625/.9671875. However, the first trained code-heavy placement produced .96484375/.965234375/.9671875 and failed the common .965 per-repetition gate. All correctness/memory gates passed. L2048 is therefore rejected as the final common configuration; it is not rescued by selecting a favorable repetition or relaxing recall. The partially prepared remaining L2048 arm sweep was cancelled during preflight.

A new uniform L4096 calibration is running remotely. Any accepted larger L requires fresh same-call training navigation/terminal traces and LFU output; old L2048 frequency layouts cannot silently be relabeled. No independent test has run in this phase.

## L4096 qualification update

All six trained PQ128 allocations completed three repetitions and passed the .965 calibration gate. The independent audit checked 9,216 query results against FP64 reranking of the same candidates and found no top-10 disagreement. All arms use the same frozen source/library, L4096, K1024, B128 and trained LFU manifest, and passed shared allocator, sampled physical delta and pinned-host gates. Calibration service times were collected while unrelated offline work was active and are not performance evidence.

The additional official PQ64 representation at the same L4096/K1024 budget completed but reached only .4515625/.4515625/.4529296875 recall. This rejects this bounded PQ64 configuration, not every possible PQ64 configuration. Its complete raw results are retained.

The independent test is prepared but must wait for remote offline GPU/CPU work to stop. Primary reported timing will be `sum_batch_service`: the sum of separately measured complete B128 production requests. Per-batch post-output audits and NPZ writes create gaps, so this is not a continuous4096-query wall time or sustained-throughput measurement. The wrapper additionally records an explicitly instrumented child wall including60-second idle guard, startup, source hashing, warmup, audits and artifact I/O; that wall is not retrieval throughput either.
