# Independent pre-run review: B/C accounting and separate native A ledger

2026-11-23. Source inspection only; this reviewer did not execute the accounting script or a numerical experiment. Reviewed `bc_trace_accounting.py` against `/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/hnsw-prefetch/{TRACE_SCHEMA.md,build_traces.py}`. The separate native A trace was checked against `native-anns-io-diagnosis-2026-11-18/native_service.py` and its existing address-audit source. No trace cohorts are combined.

## Findings reported before execution

**Corrected: offline cache bound omitted legal bypass.** Initial `belady()` always evicted a resident page before admitting a missed page. Under its explicit common receive/staging page, this is not a minimum-miss bound for admission-selective caching. With one retained page and demands A,B,A, retain A and consume B in staging: two reads, whereas mandatory insertion gives three. Root's revised source now compares incoming next-use with the farthest resident, permits bypass, rejects negative capacities, and includes this directed assertion. Re-read confirmed those changes. Heap stale-entry validation and future-next-use bookkeeping are otherwise coherent for the declared fixed stream.

**Remaining boundary: staging residency.** The current policy still does not reuse data in the common 4KiB staging page after the current access. Real staging contents need not disappear immediately: at zero retained-cache capacity, page A requested in two different waves can remain available until overwrite. Do not interpret misses of an explicitly nonretaining-stage model as an unavoidable equal-memory residual. Either implement a legal staging-hit control, or report an optimistic bound with the entire `cache_bytes + 4096` treated as page-retention capacity. The latter may relax scratch/receive constraints and must be labeled a bound, not an implemented policy. This concern is about strongest-control interpretation, not a claim that root's trace has such a winning instance.

**Corrected: negative capacity.** Initial negative CLI values bypassed normal eviction and could yield effectively unlimited cache. Revised CLI rejects negative/non-page-aligned inputs. Default requested capacities were nonnegative, so this was a robustness issue rather than evidence of an already-invalid run.

## Causal and accounting assessment

- Saved queue predictions are captured after current parent pop/current-wave visited marking but before distances for that wave. Using only that snapshot after demand drainage is legal and conservative in information; root does not consult later snapshots or future distances in implementable policies.
- Future requests are consulted only by the explicitly offline bound and coverage diagnostic. The infinite-retention opportunity set is an optimistic address-coverage set, not a deployable cache or evidence that those requests can arrive before a deadline.
- Within-wave deduplication changes request order and cache recency deliberately. Belady on the grouped stream cannot be generalized to every legal within-wave order or a different graph traversal.
- Every eager speculative miss, eviction and unused allocation is counted. Instant completed reads are a traffic-accounting order, not overlap or a reconstruction of the historical asynchronous outstanding window. Last-wave speculative waste is charged; no favorable terminal cleanup is assumed.
- Layout hashes, permutation/page occupancy and cold per-query treatment are strong provenance controls. The trace excludes upper-layer resident vectors, so full deployment memory still includes their existing copies, graph adjacency, visited/queue state, mappings and metadata in addition to the experimental cache. Those shared objects must not be called zero-cost.
- Stronger page-mate scoring, AiSAQ information placement and changed traversal remain outside this fixed-stream experiment. A positive coverage witness is not a full strongest-baseline residual.

## Separate native A trace: ledger and causality

The recovered `demand_diagnostic_v1_quality/request_*_demands.npz` corpus is separate from both q1793/q111 descriptor snapshots and SIFT1M HNSW traces. In `native_service.py`, `produce()` waits for the final GPU selection, exports positions, constructs all page keys and records the diagnostic descriptors before submitting `fetch()`. `consume()` executes raw scoring only after full fetching/gathering. Thus this source supports an all-ready, final-R demand boundary without raw-score-to-new-request feedback.

For R=20,000, the compact-output contract is 132R = 2,640,000 B, plus explicitly charged 4KiB receive staging. A page-ordered scatter can retain partial crossing records in their final slots and release staging after copying all relevant bytes; it need not retain all fetched full pages. A different valid contract is the exact selected-sector union, bounded by 192R = 3,840,000 B only after checking the trace's 4-byte alignment/132-byte-record conditions, plus the same 4KiB staging. Neither option includes keys, result arrays, page-to-record references, sorting scratch or concurrent query buffers for free.

Use one common total resource budget across each comparison, preserve final-output ownership through scoring, and charge any implementation-specific assembly metadata. Claiming a streaming compact gather is feasible as address/byte accounting does not show that the existing native implementation already performs it efficiently. The current implementation retains full host page arrays before gather; a new one-page path is an accounting/control alternative, not a measured native optimization.

All-ready plus complete per-page consumers and retained useful output allows an ordinary one-read-per-distinct-page construction. It does not establish physical NAND sense counts, latency or cross-query cache behavior. Root must recheck the recovered archive/NPZ provenance independently; no old q1793/q111 values, allocation snapshots or device assumptions transfer to this cohort.

## Closure before execution

Re-read root's revised source: total-slot ordinary LRU and top8 controls now use C+1 retained pages with zero separately allocated staging, receiving each miss directly into its replacement slot. All variants assert the same total (C+1)*4096 physical-page budget. The total-budget OPT remains explicitly optimistic; its free-bypass relaxation must not be interpreted as an implementable policy. The source issues above are addressed for timing-free fixed-stream accounting. No numerical result or deployment-performance acceptance is implied, and this reviewer did not run or transfer the trace.
