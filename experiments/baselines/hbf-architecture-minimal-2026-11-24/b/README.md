# Native graph organization controls

This directory contains isolated modifications of GustANN for LAION10M raw squared L2. Old experiment sources are unmodified. Remote root: `/home/kec23008/hbf-architecture-minimal-2026-11-24/b` on cloudsys02.

## Evidence boundary

The machine has RTX A6000 **GDDR6**, not HBM, and no HBF hardware. Measurements are real native CUDA search plus mapped host backing, pinned staging and actual PCIe transfers. First passes can include backing-file page faults. Explicit `BC_FEEDBACK_US` inserts a wall-clock delay after host copying and before GPU consumption while retaining the context/staging credit. It is a causal intervention on this endpoint, not an HBF product configuration, bandwidth model, NAND sense observation or physical bank trace.

The raw dataset (20.49 GB) fits the physical 48 GB GPU. Experiments enforce an **8 GiB algorithm allocation budget**; context usage is measured separately. Thus this is a constrained-capacity experiment, not evidence that the dataset exceeds the card's physical memory. Host pinned limit is 1 GiB; read-only backing capacity is reported separately. At most 8 CPU computation/supply workers are allowed; async graph control uses one orchestration worker plus at most four refinement workers. CUDA driver helper threads are not counted as computation workers.

GPU0 measurements are diagnostic. Formal cross-organization comparisons must use the parent-coordinated GPU1 window with no competing PCIe traffic. They enable `BC_PREFAULT_HOST=1`: read-only `MADV_POPULATE_READ` (or per-page touch fallback) populates every backing mapping before timing, with separate startup cost and minor/major fault counts. Each timed repetition also records process minor/major faults and input blocks. This does not populate GPU cache or change algorithm read counts. Cold-host first passes are a separate diagnostic. Primary offered query window is at most 128 inflight queries: C1×128 or C4×32. B4096 is a separate offline throughput frontier, not the same batch latency.

## Fixed data and validation

- Base: `/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin`, float32 `[10004480,512]` plus 8-byte header; no normalization.
- Query: `/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin`.
- GT: `/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy`.
- Tune/cache training: query rows `[0,512)`; held-out: `[512,4608)`.
- Native graph/PQ: canonical original R64 Vamana, PQ256, native search L768. Original records are 2308 B each, one record per 4 KiB index page.
- Native index: `/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index`.
- PQ prefix: `/home/kec23008/hbf-diskann-2026-11-23/laion256_pq`.

`audit_run.py` calculates recall from saved IDs and validates observed request ordering. Trace passes and timing passes are separate. GPU event labels are **host observations/submissions**, not GPU instruction timestamps. Packed-raw page IDs are `node_id // 2`; original record page IDs are `node_id`. Cache-hit events count logical uses; physical misses are separately counted. Missing duplicate-node request events in the deferred path can represent legal within-chunk physical-page coalescing. Expanded IDs, when enabled, retain the complete query path.

## Implemented controls

1. **Coupled native GustANN.** GPU PQ frontier chooses one next node, host supplies its original full 4 KiB record, CUDA stages the entire page then executes original merge/distance/top-k kernels. Optional static GPU page cache stores complete 4 KiB records.
2. **Resident adjacency, all expanded nodes refined.** The entire adjacency and PQ codes reside on device. Native frontier and stopping decisions are unchanged. All expanded node IDs are recorded on GPU; exact FP32 refinement occurs terminally using the original native warp distance/top-k helpers. This is an equivalence control, not a new algorithm.
3. **Packed raw, static cache, terminal page coalescing.** Raw vectors are stored two per 4 KiB logical page. Packed GPU cache has the same byte accounting, with a dense node-to-cache-slot mapping. Terminal reads coalesce physical pages within the available context chunk; all original candidates are still evaluated. Optional per-context async workers overlap terminal work with other contexts' navigation, without using future queries.
4. **Recall-tuned terminal cap.** `BC_RERANK_R` records native PQ distance for each expanded node on GPU and chooses the best R for exact refinement. This changes candidate semantics and must be matched by recall; it is a compatible strong baseline, not an equal-output control or novelty claim.
5. **R32 edge controls.** Parent-generated geometry32 and local32 overlays share the same original R64 candidate universe and equal per-node degree. `BC_SEARCH_DEGREE=32` uses 132 B/node resident adjacency and a native 32-thread expansion block for both. The original external record layout remains fixed. R64 is retained as a stronger baseline; the edge controls are not complete GPU-Starling.

Full graph fit is important: original adjacency (2.601 GB) plus PQ256 (2.561 GB) fits the 8 GiB budget. Native exact distances only maintain output top-k; they do not determine the PQ frontier or stopping criterion. Therefore per-node external raw/adjacency waits are not an unavoidable graph-search dependency at this capacity point.

## Reproduction and controls

`driver.cpp` arguments:

```
index pqprefix query offset count L per_context_batch output_prefix
```

The driver keeps static PQ resident across repetitions, saves every repetition's IDs/distances/found counts, and records wall time including search setup and completion. First repetition is explicitly marked warmup (`rep=-1`). Cache population/index loading precedes search timing and must be separately reported for cold-start claims.

Important environment options:

- `CUDA_VISIBLE_DEVICES`, `BC_CONTEXTS`, `BC_WARMUPS`, `BC_REPS`
- `BC_SPLIT_ADJ=1`, `BC_RAW_FBIN=<base.fbin>`
- `BC_CACHE_IDS=<training ranking.u32>`, `BC_CACHE_PAGES=<physical page cap>`
- `BC_ASYNC_REFINE=1`, `BC_RERANK_R=<candidate cap>`
- `BC_FEEDBACK_US=<delay>` (diagnostic intervention only)
- `BC_GATE_TRACE`, `BC_PHASE_TRACE`, `BC_GATE_SUMMARY`
- `BC_RECORD_EXPANDED=1`, `BC_EXPANDED_OUT`, `BC_EXPANDED_CAP=2048`
- `BC_EDGE_OVERLAY=<uint32[N,65]>`, `BC_SEARCH_DEGREE=32`

`extend_cache.py` generates the common ranking using only training visits and fixed graph adjacency: visit count plus 0.1 times neighbors' normalized visit counts. A cache configuration takes a prefix of the ranking according to its own remaining byte budget. Packed raw deduplicates paired nodes into physical pages. No test-query popularity is used. Training queries can therefore have nearly all hits; tuning performance is not held-out performance.

`run_controls.py` records command, relevant environment and binary SHA256, executes warmup/repetitions, then audits recall. Root owns serialized formal measurement windows.

## Results verified so far

- All 4096 held-out queries: **3,179,034 expanded nodes**, maximum **1,291/query**. Coupled versus resident-adjacency all-expanded control has exactly the same expanded node sequence for every query and bit-identical output IDs and FP32 distances. Recall@10 is **0.9693115234375**.
- This remains true with static caching, packed raw and async controls in the tested smoke/full runs. These controls do not establish a speedup: diagnostic zero-delay all-expanded split configurations have been slower than coupled native GustANN.
- Top64 terminal cap: training recall **0.96640625**, above .96; held-out recall is **0.9667724609375** (4096 queries, all three repeats stable).
- The additional monitored L512 coupled control reaches recall **.960791015625** and **1,436.79 QPS**, faster than the measured L768 resident/top64 configuration at **1,150.66 QPS**. These are configurations satisfying a common mean-recall floor, not exactly matched recall or a globally exhaustive frontier.
- Delay sensitivity decreases after dependency separation, but the delay is artificial. No HBF performance conclusion follows.

Detailed logs, per-query outputs, budgets, commands and trace artifacts are remote under `results/`. `revisions/async-packed-v1/` freezes the exact-output async/packed control source and binary. `revisions/cap-degree-v2/` freezes the PQ-cap and compact-degree implementation. The final formal implementation, including independent-review and CPU-affinity fixes, is frozen as `revisions/formal-affinity-v4/`. Their `sha256.json` manifests identify every source and binary.

## Remaining limitations

- Resident-adjacency traversal still uses native GustANN's host-orchestrated GPU rounds; it is not a persistent CAGRA-quality traversal kernel. Parent is independently deploying official compressed CAGRA.
- The initial terminal top-R selection is CPU-side after copying GPU PQ scores. Its cost is included, and an optimized GPU selection is a possible compatible improvement if it matters.
- Static cache and terminal coalescing are implemented; this is not an online optimal cache, a full GPU-Starling reproduction, or a bank-aware controller.
- Real HBF bank/sense/credit behavior is unknown. No current result establishes a need to change a controller.

## Independent implementation review

The C agent inspected GPU PQ-score recording, terminal top-R, page coalescing and async lifecycle. It found no future-information use or frontier mutation in those paths, but identified a performance confound: the initial `bc_raw_copy` held the global instrumentation mutex while copying each page. The corrected version releases that lock around the actual `memcpy`, so per-context supply workers can overlap; trace-off also avoids retaining per-read trace records. Task destruction now waits for an outstanding refinement future before releasing buffers. The earlier C4 async timings are therefore **diagnostic results from an insufficiently parallel implementation**, not a strong-baseline limit.

Top-R ties use the node's original expansion position, not global vector ID. This is the explicit candidate-selection policy for this baseline; only matched recall, not tied ordering equivalence with other libraries, is claimed.
