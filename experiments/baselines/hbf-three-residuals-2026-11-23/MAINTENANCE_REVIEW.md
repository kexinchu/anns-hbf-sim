# Independent maintenance consistency review

2026-11-23. Reviewed the evidence note, capture source, original audit source/output and retained native manifest/events/summary. Performed a separate timing-free local audit of hashes, operation pairing, logical states and exact quality; did not execute the native engine, contact a remote host or transfer data. Preserved all original capture artifacts. Independent results: [MAINTENANCE_REVIEW_CHECKS.json](MAINTENANCE_REVIEW_CHECKS.json).

## Disposition

The evidence supports **a completed native-engine operation/correctness fixture on genuine SIFT data under a constructed serial workload**. It supports neither a production trace nor a comparative E/F performance result. There is no record-copy identity or physical GC evidence, and no basis to exclude E/F/H/G. The report's current statement that duplicate movement remains unvalidated is appropriate.

The original audit does not itself verify whole-file input/script/event hashes or fully join begin/ack/query pairs. This is a coverage limitation of that checker, not an observed inconsistency. The independent checks below close these particular gaps for the saved capture. No data mismatch was found.

## Independently checked provenance

Verified the complete source HDF5 SHA256 `dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984`. Compared all exported first 150,000 train vectors and 256 test queries, in chunks, against that HDF5: exact array equality. Thus the actual 20k initial set and update rows are backed by the original data, not synthetic vector values. The operation order is intentionally constructed and must remain labeled as such.

Verified both entire `.fbin` files against both the input-export manifest and native-capture manifest. Verified the local capture script against `manifest.source_sha256`, the complete `events.jsonl` against `summary.events_sha256`, and the archive against the recorded audit SHA256. Exact hashes are retained in the independent JSON.

The native engine binary's version/path/hash are recorded in the capture manifest. This reviewer did not retrieve or rehash the remote wheel, and does not independently establish its exact build-source commit. The report correctly distinguishes the executed versioned wheel from a separately cloned current source and from the unavailable pinned LSM-Vec paper artifact. A working successor engine is not a reproduction of that missing baseline.

## Serial state and quality checks

Independently verified all 720 event sequence numbers and nondecreasing monotonic timestamps. Every insert/delete/update begins with the current wrapper version and expected prior row. Insert IDs are absent before insertion; update/delete IDs exist. Every acknowledgment matches its begin event's operation, logical ID, input row, prior row and vector hash, then advances the external version exactly once. No query overlaps a pending mutation.

Paired every query begin/end by phase, query row and version. Rebuilt the active ID→row map and checked its recorded hash and active count at query begin. Verified exactly ten distinct returned IDs, all active, and ten finite returned distances. The 224 queries cover seven evaluated versions: 0, 32, 48, 64, 96, 112 and 128. Final active count is 20,032 after 64 inserts, 32 deletes and 32 replacements.

Recomputed each query's exact current-set squared-L2 top-10 in FP64 using direct differences and a stable logical-ID tie break, independently of the capture's FP32 norm/dot calculation and the original audit's FP64 norm/dot calculation. Every exact list agrees with the capture. Recomputed recall matches all saved query and phase values and the mean **0.9928571428571429**. No inactive/deleted returned ID was found.

This validates current-live-set membership and sampled serial read-after-ack behavior. The external wrapper's version is not engine MVCC. There are no concurrent mutation/query races, atomic whole-graph snapshot test, process restart, power failure or crash-recovery check. Every query after a phase shares that phase's active state; this does not establish visibility at every intermediate acknowledged version. SQ8-returned distances were not asserted equal to original-vector FP64 distances; recall uses original-vector truth, which is the correct declared quality contract.

## Resource and I/O interpretation

The capture fixes two CPU-affinity cores and exposes native settings, including an 8MiB block cache and vector/edge-cache parameters. These are configuration values, not a complete enforced memory limit. The recorded 112,180KiB high-water RSS includes wrapper, truth computation, engine and other process allocations; it cannot be attributed to the index alone. `db_target_size` is not actual usage. The small 20k state is resident-feasible and does not qualify as out-of-core evidence.

The eight file-size snapshots and `/proc/self/io` counters are consistent with coarse execution accounting. The final listed file footprint is the **flushed, before-close snapshot**, not a proof of durable post-reopen state or completed compaction/cleaning. Flush/close API returns do not prove that every maintenance cycle relevant to steady state occurred.

In particular, `wchar`, `write_bytes`, canceled writes and file-size changes cannot identify which graph record moved, why it moved, or whether two subsystems copied the same version. Logging, buffered writes, background work and filesystem behavior contribute. Zero `read_bytes` is compatible with cache residency and is not absence of logical reads or future storage demand. Tombstone/insertion counters can be reported as observed counters; they do not establish physical copy amplification or GC cost.

## Required next evidence and stopping boundary

For E/F duplicate movement, retain the same logical record/version and content hash through source/destination offsets, operation trigger and completion/retirement for both index maintenance and any distinct host allocator/cleaner. Host instrumentation can prove host-layer duplicate movement; hidden NAND FTL movement requires separate evidence. Match completed maintenance, freshness, recall, spare capacity and all metadata across executable native alternatives. The present single-engine fixture provides no strongest-baseline comparison.

For H, repeated correctness queries are not observed hotspot persistence, and no replica-placement/routing lifecycle was captured. For G, serial execution cannot establish tenant interference or fairness. Those routes remain unresolved, not disproved. No simulated physical mapping or unrelated arrival trace should be appended to manufacture the missing event chain.
